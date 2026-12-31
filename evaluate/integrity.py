"""Run identity, shard completion and exact coverage checks shared by the five tasks."""
import fcntl
import hashlib
import json
import os
import re
import warnings
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile


@contextmanager
def atomic_path(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=".partial-", delete=False) as f:
        tmp = Path(f.name)
    try:
        yield tmp
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def write_json(obj, path):
    with atomic_path(path) as tmp:
        tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")


def unique_dict(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate JSON key: {k}")
        result[k] = v
    return result


def read_json(path):
    return json.loads(Path(path).read_text(), object_pairs_hook=unique_dict)


def coverage(actual, expected, label):
    actual, expected = list(actual), list(expected)
    if len(set(expected)) != len(expected):
        raise ValueError(f"Duplicate ID in {label} reference")
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError(f"{label}: expected {len(expected)} unique entries, got "
                         f"{len(actual)} ({len(set(actual))} unique). Check missing or stale shards.")


def checkpoint_identity(checkpoint):
    root = Path(checkpoint).resolve(strict=True)
    files = {}
    for p in sorted(root.rglob("*")):
        rel = p.relative_to(root)
        if p.is_file() and not any(part.startswith(".") for part in rel.parts):
            stat = p.stat()
            files[str(rel)] = [stat.st_size, stat.st_mtime_ns]
    if not files:
        raise ValueError(f"No checkpoint files in {root}")
    return {"root": str(root), "files": files}


def reference_digest(cfg, data_root, marigold_dir=None):
    """Fingerprint the small reference file that defines the run's examples."""
    name = cfg.get("benchmark")
    if name == "dense":
        from evaluate.benchmarks.dense import DATASETS
        path = Path(marigold_dir or "third_party/Marigold") / DATASETS[cfg["dataset"]]["split"]
    else:
        filename = {"mmmu": "mmmu/answer_dict_val.json",
                    "refcoco": "refcoco/refcoco_val.jsonl",
                    "geneval": "geneval/evaluation_metadata_long.jsonl"}.get(name)
        if not filename:
            return None
        path = Path(data_root) / filename
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def check_marker(path, index):
    # Early runs may have an empty marker instead of a JSON record.
    if not path.is_file() or (path.stat().st_size and read_json(path).get("shard") != index):
        raise ValueError(f"Invalid completion marker for shard {index}: {path}")


def read_run(root):
    """Read a run manifest. Unversioned files use the format 1 schema."""
    run = read_json(Path(root) / "run.json")
    version = run.get("format_version", 1)
    if type(version) is not int or version != 1:
        raise ValueError("Unsupported run format. Use the matching evaluation version.")
    if type(run.get("shards")) is not int or not 1 <= run["shards"] <= 65536:
        raise ValueError("Invalid shard count in run.json")
    return run


def legacy_config(root):
    import yaml
    root = Path(root)
    path = root / "config_used.yaml"
    if (root / ".lock").exists() or any(root.glob(".started-*")) or any(root.glob(".done-*")):
        raise ValueError("Missing run.json for a tracked run. Restore the original manifest.")
    if not path.is_file():
        raise ValueError("Expected run.json or the original config_used.yaml")
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict) or "benchmark" not in cfg:
        raise ValueError("Invalid legacy config_used.yaml")
    warnings.warn("This run has no manifest. Only the configuration and prediction coverage can be checked.",
                  UserWarning, stacklevel=2)
    return cfg


def begin_shard(args, cfg):
    import yaml
    root = Path(args.output_dir)
    i, n = args.shard
    run = {"config": cfg, "data": str(Path(args.data_root).resolve()),
           "checkpoint": checkpoint_identity(args.checkpoint),
           "modalities": Path(args.modality_config).read_text(),
           "shards": n, "limit": args.limit}
    digest = reference_digest(cfg, args.data_root, getattr(args, "marigold_dir", None))
    manifest = root / "run.json"
    if (root / "config_used.yaml").exists() and not manifest.exists():
        raise ValueError("Legacy runs support scoring only. Generate into a fresh directory.")
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not manifest.exists():
            if any(p.name not in {".lock", "logs"} for p in root.iterdir()):
                raise ValueError("Untracked output directory. Choose a new output directory.")
            if digest is not None:
                run["reference_sha256"] = digest
            write_json({"format_version": 1, **run}, manifest)
        else:
            saved = read_run(root)
            if saved.get("reference_sha256", digest) != digest:
                raise ValueError("Benchmark reference changed. Choose a new output directory.")
            if any(saved.get(k) != v for k, v in run.items()):
                raise ValueError("Run settings or checkpoint changed. Choose a new output directory.")
        config_file = root / "config_used.yaml"
        if not config_file.exists():
            with atomic_path(config_file) as tmp:
                tmp.write_text(yaml.safe_dump(cfg))
        elif yaml.safe_load(config_file.read_text()) != cfg:
            raise ValueError("config_used.yaml conflicts with run.json")
        started = root / f".started-{i}"
        if started.exists() and not args.resume:
            raise ValueError(f"Shard {i} already started. Use --resume or a new output directory.")
        started.touch()
        done = root / f".done-{i}"
        if done.exists():
            check_marker(done, i)
            return False
        return True


@contextmanager
def shard_writer(args, cfg):
    """Keep a per-shard lease for the entire generation, including --resume."""
    root = Path(args.output_dir)
    i, _ = args.shard
    if not begin_shard(args, cfg):
        yield False
        return
    with (root / f".started-{i}").open("a") as marker:
        try:
            fcntl.flock(marker, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError(f"Shard {i} is still running") from exc
        done = root / f".done-{i}"
        if done.exists():
            check_marker(done, i)
            yield False
            return
        yield True
        write_json({"shard": i}, done)


def check_complete(root, cfg=None, data_root=None, marigold_dir=None):
    import yaml
    root = Path(root)
    legacy = not (root / "run.json").exists()
    run = {"config": legacy_config(root)} if legacy else read_run(root)
    if cfg is not None and cfg != run["config"]:
        raise ValueError("Score config differs from generation config")
    if legacy:
        return run
    if data_root is not None and str(Path(data_root).resolve()) != run["data"]:
        raise ValueError("Data root differs from generation")
    config_file = root / "config_used.yaml"
    if config_file.exists() and yaml.safe_load(config_file.read_text()) != run["config"]:
        raise ValueError("config_used.yaml conflicts with run.json")
    if data_root is not None and "reference_sha256" in run:
        if reference_digest(run["config"], data_root, marigold_dir) != run["reference_sha256"]:
            raise ValueError("Benchmark reference differs from generation")
    if run["limit"]:
        raise ValueError("Scoring requires a full run without --limit")
    coverage([p.name for p in root.glob(".done-*")],
             [f".done-{i}" for i in range(run["shards"])], "Completed shards")
    for index in range(run["shards"]):
        check_marker(root / f".done-{index}", index)
    return run


def shard_files(root, prefix):
    root = Path(root)
    if (root / "run.json").is_file():
        n = read_run(root)["shards"]
    else:
        paths = list(root.glob(prefix + "*.json"))
        if not paths:
            raise ValueError(f"No {prefix} files in {root}")
        n = len(paths)
        if not all(re.fullmatch(re.escape(prefix) + r"[0-9]+_of_[0-9]+\.json", p.name) for p in paths):
            raise ValueError("Unexpected legacy prediction filename")
    paths = [root / f"{prefix}{i}_of_{n}.json" for i in range(n)]
    coverage(root.glob(prefix + "*.json"), paths, "Prediction files")
    return paths
