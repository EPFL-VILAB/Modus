"""Check local evaluation inputs on a CPU without fetching data or loading the model."""
import argparse
import json
import tarfile
from pathlib import Path
from types import SimpleNamespace

import yaml
from PIL import Image

from evaluate.benchmarks import dense, refcoco
from evaluate.geneval_scorer.validate import check_prompts
from evaluate.integrity import coverage, read_json
from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG


def require_file(path):
    if not path.is_file() or not path.stat().st_size:
        raise FileNotFoundError(f"Missing or empty: {path}")


def check_mmmu(root):
    import pyarrow.parquet as pq
    folder = root / "mmmu"
    answers = read_json(folder / "answer_dict_val.json")
    if len(answers) != 900:
        raise ValueError("Expected 900 MMMU answers")
    ids = []
    for subject in CAT_SHORT2LONG.values():
        files = sorted((folder / subject).glob("validation-*.parquet"))
        if not files:
            raise FileNotFoundError(f"Missing validation parquet for {subject}")
        for path in files:
            ids.extend(pq.ParquetFile(path).read(columns=["id"])["id"].to_pylist())
    coverage(ids, answers, "MMMU question IDs")
    return f"{len(ids)} question IDs across {len(CAT_SHORT2LONG)} subjects"


def check_refcoco(root):
    sizes = {}
    for row in refcoco.load_rows(root):
        rel = Path(row["image"])
        size = row["width"], row["height"]
        if sizes.setdefault(rel, size) != size:
            raise ValueError(f"Conflicting dimensions: {rel}")
    if len(sizes) != 1500:
        raise ValueError("Expected 1,500 distinct COCO images")
    for rel, size in sizes.items():
        with Image.open(root / rel) as im:
            if im.size != size:
                raise ValueError(f"Incorrect COCO image size: {rel}")
            im.load()
    return "10,834 expressions and 1,500 decoded images"


def check_dense(root, marigold, task):
    config = "diode_depth" if task == "diode" else task
    cfg = yaml.safe_load((Path(__file__).parent / "configs" / (config + ".yaml")).read_text())
    spec = dense.DATASETS[task]
    for field in ("config", "script", "split"):
        require_file(marigold / spec[field])
    files = dense.split_files(cfg, SimpleNamespace(marigold_dir=marigold, output_dir=root))
    images = root / spec["images"]
    for rel, _ in files:
        with Image.open(images / rel) as im:
            im.verify()
    lines = [line.split() for line in (marigold / spec["split"]).read_text().splitlines()
             if line.strip()]
    if any(len(row) != (3 if task == "diode" else 2) for row in lines):
        raise ValueError(f"Invalid {task} split")
    targets = [Path(x) for row in lines for x in row[1:]]
    if any(p.is_absolute() or ".." in p.parts for p in targets):
        raise ValueError(f"Invalid {task} target path")
    if task == "diode":
        archive = root / spec["base"] / "diode/diode_val.tar"
        with tarfile.open(archive, "r:") as tar:
            # The pinned Marigold loader calls extractfile with the literal ./ prefix.
            members = {m.name for m in tar if m.isfile() and m.size}
        for name in [rel for rel, _ in files] + targets:
            if "./" + str(name) not in members:
                raise ValueError(f"{archive} is missing {name}")
    else:
        for name in targets:
            require_file(images / name)
    return f"{len(files)} input images and corresponding metric files"


def check_geneval(root):
    folder = root / "geneval"
    path = folder / "evaluation_metadata_long.jsonl"
    prompts = [json.loads(line) for line in path.read_text().splitlines()]
    check_prompts(prompts)
    require_file(folder / "detector/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth")
    return "553 prompts and a nonempty detector checkpoint"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_root", type=Path, required=True)
    parser.add_argument("--marigold_dir", type=Path, default=Path("third_party/Marigold"))
    tasks = ("mmmu", "refcoco", "diode", "nyuv2_normals", "geneval")
    parser.add_argument("tasks", nargs="*", help="Defaults to all of " + ", ".join(tasks))
    args = parser.parse_args()
    failed = []
    for task in args.tasks or tasks:
        if task not in tasks:
            parser.error(f"Unknown benchmark: {task}")
        try:
            if task in dense.DATASETS:
                message = check_dense(args.data_root, args.marigold_dir, task)
            else:
                func = {"mmmu": check_mmmu, "refcoco": check_refcoco, "geneval": check_geneval}[task]
                message = func(args.data_root)
            print(f"{task} OK  {message}", flush=True)
        except Exception as exc:
            print(f"{task} FAILED  {exc}", flush=True)
            failed.append(task)
    if failed:
        raise SystemExit("Input checks failed for " + ", ".join(failed))


if __name__ == "__main__":
    main()
