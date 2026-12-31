"""RefCOCO val: box generation (sharded) and accuracy at IoU >= 0.5."""
import json
import os
import re
from pathlib import Path

import numpy as np
from PIL import Image

from evaluate.common import call, instruction_flags, log, resize_image, seed_all, shard_indices
from evaluate.integrity import coverage, read_json, shard_files, write_json

COORD = re.compile(r"<\|([xy]\d)_(\d+)\|>")


def load_rows(data_root):
    """<data_root>/refcoco/refcoco_val.jsonl, written by scripts/prepare_refcoco.py."""
    with open(os.path.join(data_root, "refcoco", "refcoco_val.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    if len(rows) != 10834 or len({r["sent_id"] for r in rows}) != 10834:
        raise ValueError("Expected 10,834 unique RefCOCO validation expressions")
    for row in rows:
        rel = Path(row["image"])
        w, h = row["width"], row["height"]
        x1, y1, x2, y2 = row["bbox"]
        if rel.is_absolute() or ".." in rel.parts:
            raise ValueError(f"Invalid COCO path: {rel}")
        if not (0 <= x1 < x2 <= w + 0.01 and 0 <= y1 < y2 <= h + 0.01):
            raise ValueError(f"Invalid RefCOCO annotation for {row['sent_id']}")
    return rows


def iou_xyxy(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def parse_box(text, width, height):
    """The model writes four coordinate tokens in [0, 999] relative to the input image;
    they are mapped to the original image size. Missing tokens give an empty box."""
    d = {k: float(v) for k, v in COORD.findall(text)}
    if not all(k in d for k in ("x1", "y1", "x2", "y2")):
        return [0.0, 0.0, 0.0, 0.0]
    return [d["x1"] / 999.0 * width, d["y1"] / 999.0 * height, d["x2"] / 999.0 * width, d["y2"] / 999.0 * height]


def generate(inferencer, cfg, args):
    rows = load_rows(args.data_root)
    idx = shard_indices(len(rows), args.shard, args.limit)
    seed_all(cfg.get("seed", 0))
    outs = []
    for c, j in enumerate(idx):
        r = rows[j]
        image = Image.open(os.path.join(args.data_root, r["image"])).convert("RGB")
        if image.size != (r["width"], r["height"]):
            raise ValueError(f"COCO size mismatch: {r['image']}")
        image = resize_image(image, cfg.get("resize"))
        prompt = cfg.get("prompt_prefix", "[start grounding the phrase] ") + r["sent"]
        hyper = dict(
            max_think_token_n=cfg.get("max_new_tokens", 1000),
            do_sample=cfg.get("do_sample", False),
            text_temperature=cfg.get("temperature", 0.2),
            modality_type_dict={"condition": ["image", "text"], "target": ["det"]},
            cfg_text_scale=cfg.get("cfg_text_scale", 1.0),
            **instruction_flags(cfg),
        )
        res = call(inferencer, hyper, image=image, text=prompt, understanding_output=True)
        text = res["text"]
        if isinstance(text, list):
            text = text[-1] if text else ""
        text = text or ""
        box = parse_box(text, r["width"], r["height"])
        outs.append({"idx": j, "sent_id": r.get("sent_id"), "answer": text, "pred_bbox": box,
                     "gt_bbox": r["bbox"], "iou": iou_xyxy(box, r["bbox"])})
        if c % 200 == 0:
            acc = np.mean([o["iou"] >= 0.5 for o in outs])
            log(f"refcoco {c}/{len(idx)} accuracy so far {acc:.3f}")
    write_json(outs, os.path.join(args.output_dir, f"predictions_shard{args.shard[0]}_of_{args.shard[1]}.json"))


def score(cfg, args):
    dest = getattr(args, "score_dir", None) or args.output_dir
    outs = []
    for f in shard_files(args.output_dir, "predictions_shard"):
        outs.extend(read_json(f))
    rows = load_rows(args.data_root)
    n_expected = len(rows)
    coverage([o["idx"] for o in outs], range(n_expected), "RefCOCO expressions")
    values = []
    for o in outs:
        row = rows[o["idx"]]
        if row["sent_id"] != o["sent_id"] or row["bbox"] != o["gt_bbox"]:
            raise ValueError("Prediction does not match the RefCOCO annotation")
        box = parse_box(o["answer"], row["width"], row["height"])
        values.append(iou_xyxy(box, row["bbox"]))
    ious = np.array(values)
    result = {"benchmark": "refcoco_val", "num_expressions": len(outs), "expected": n_expected,
              "correct": int((ious >= 0.5).sum()), "accuracy": float((ious >= 0.5).mean() * 100),
              "mean_iou": float(ious.mean())}
    write_json(result, os.path.join(dest, "score.json"))
    return result
