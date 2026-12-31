"""DIODE depth and NYUv2 surface normals: prediction (sharded), then the Marigold evaluation scripts.

Predictions are written as .npy files with the names the Marigold eval scripts expect:
  depth:   <out>/npy/<subdir>/pred_<rgb basename>.npy, one channel (mean of the generated RGB, 0-255 scale)
  normals: <out>/npy/<subdir>/<rgb basename>.npy, [3, H, W] in [-1, 1]
"""
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from evaluate.integrity import atomic_path, coverage, write_json

import numpy as np
from PIL import Image

from evaluate.common import call, instruction_flags, log, seed_all, shard_indices

# image folder under --data_root, Marigold split file, Marigold dataset config, Marigold eval script
DATASETS = {
    "diode": dict(images="diode_val", split="data_split/diode_depth/diode_val_all_filename_list.txt",
                  config="config/dataset_depth/data_diode_all.yaml", script="script/depth/eval.py",
                  base="marigold_depth"),
    "nyuv2_normals": dict(images="marigold_normals/nyuv2/test", split="data_split/nyu_normals/nyuv2_test.txt",
                          config="config/dataset_normals/data_nyu_test.yaml", script="script/normals/eval.py",
                          base="marigold_normals"),
}


def split_files(cfg, args):
    spec = DATASETS[cfg["dataset"]]
    lines = (Path(args.marigold_dir) / spec["split"]).read_text().splitlines()
    entries = []
    for line in lines:
        if not line.strip():
            continue
        rel = Path(line.split()[0])
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Unexpected split path: {rel}")
        prefix = "pred_" if cfg["target"] == "depth" else ""
        name = rel.with_name(prefix + rel.stem + ".npy")
        entries.append((rel, Path(args.output_dir) / "npy" / name))
    expected = {"diode": 771, "nyuv2_normals": 654}[cfg["dataset"]]
    if len(entries) != expected or len({p for _, p in entries}) != expected:
        raise ValueError(f"Expected {expected} unique predictions")
    return entries


def validate_prediction(path, image_path, target):
    with Image.open(image_path) as image:
        shape = (image.height, image.width)
    if target == "normal":
        shape = (3, *shape)
    arr = np.load(path, allow_pickle=False)
    if arr.shape != shape or not np.isfinite(arr).all():
        raise ValueError(f"Invalid prediction {path}")


def generate(inferencer, cfg, args):
    from data.data_utils import pil_img2rgb

    spec = DATASETS[cfg["dataset"]]
    files = split_files(cfg, args)
    target = cfg["target"]
    for c, j in enumerate(shard_indices(len(files), args.shard, args.limit)):
        rel, npy_path = files[j]
        image_path = Path(args.data_root) / spec["images"] / rel
        if npy_path.is_file():
            try:
                validate_prediction(npy_path, image_path, target)
                continue
            except (ValueError, EOFError):
                log(f"Regenerating invalid map {npy_path}")
        image = pil_img2rgb(Image.open(image_path))
        seed_all(cfg.get("seed", 0))  # same seed before every image
        hyper = dict(
            cfg_text_scale=cfg["cfg_text_scale"], cfg_img_scale=cfg["cfg_img_scale"],
            cfg_interval=cfg["cfg_interval"], timestep_shift=cfg["timestep_shift"],
            num_timesteps=cfg["num_timesteps"], cfg_renorm_min=cfg["cfg_renorm_min"],
            cfg_renorm_type=cfg["cfg_renorm_type"],
            modality_type_dict={"condition": ["rgb"], "target": target},
            **instruction_flags(cfg),
        )
        pred = call(inferencer, hyper, image=image)["image"]
        if isinstance(pred, (list, tuple)):
            pred = pred[-1]
        if isinstance(pred, np.ndarray):
            pred = Image.fromarray(pred)
        if pred.size != image.size:
            pred = pred.resize(image.size, Image.BICUBIC)
        arr = np.array(pred).astype(np.float32)
        out = (arr.mean(axis=2) if arr.ndim == 3 else arr) if target == "depth" else ((arr / 255.0 * 2) - 1).transpose(2, 0, 1)
        os.makedirs(os.path.dirname(npy_path), exist_ok=True)
        with atomic_path(npy_path) as tmp, tmp.open("wb") as f:
            np.save(f, out.astype(np.float32))
        if c % 20 == 0:
            log(f"{cfg['dataset']} {c}: {rel}")


def score(cfg, args):
    dest = getattr(args, "score_dir", None) or args.output_dir
    dest = Path(dest).resolve()
    spec = DATASETS[cfg["dataset"]]
    root = Path(args.output_dir).absolute()
    files = split_files(cfg, args)
    coverage((root / "npy").rglob("*.npy"), [p.absolute() for _, p in files], "Dense maps")
    for rel, path in files:
        validate_prediction(path, Path(args.data_root) / spec["images"] / rel, cfg["target"])
    cmd = [sys.executable, spec["script"], "--base_data_dir",
           str(Path(args.data_root).resolve() / spec["base"]),
           "--dataset_config", spec["config"], "--prediction_dir", str(root / "npy")]
    if cfg["target"] == "depth":
        cmd += ["--alignment", "least_square_disparity"]
    if args.no_cuda:
        cmd += ["--no_cuda"]
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        subprocess.run(cmd + ["--output_dir", tmp], cwd=args.marigold_dir, check=True)
        report, = Path(tmp).glob("eval_metric*.txt")
        text = report.read_text()
        # Marigold can warn and skip a missing prediction. Verify actual coverage.
        per_sample = Path(tmp) / "per_sample_metrics.csv"
        with per_sample.open(newline="") as f:
            names = [Path(row["filename"]) for row in csv.DictReader(f)]
        expected = [p.absolute().relative_to(root / "npy") if cfg["target"] == "depth"
                    else rel for rel, p in files]
        coverage(names, expected, "Marigold scored samples")
        (dest / "metric").mkdir(exist_ok=True)
        report.replace(dest / "metric" / report.name)
        per_sample.replace(dest / "metric" / per_sample.name)
    metric = "abs_relative_difference" if cfg["target"] == "depth" else "mean_angular_error"
    rows = [line.split() for line in text.splitlines() if line.strip() and not line.strip().startswith("-")]
    for header, values in zip(rows, rows[1:]):
        if metric in header and len(values) == len(header):
            metrics = dict(zip(header, map(float, values)))
            if not np.isfinite(list(metrics.values())).all():
                raise ValueError("Non-finite Marigold metric")
            result = {"benchmark": cfg["dataset"], **metrics}
            write_json(result, dest / "score.json")
            return result
    raise ValueError(f"Marigold output missing {metric}")
