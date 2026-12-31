"""Build <data_root>/refcoco/refcoco_val.jsonl (10,834 expressions) and download the 1,500 COCO train2014 images it uses.

Source annotations: Hugging Face dataset jxu124/refcoco (validation split), pinned revision.
Images: COCO train2014, via its public S3 bucket or an existing local copy.

usage: python evaluate/scripts/prepare_refcoco.py --data_root data/eval
"""
import argparse
import json
import os
import urllib.request
import time
from pathlib import Path
from PIL import Image

REPO, REVISION = "jxu124/refcoco", "9fba8200c5326e996f789191f095bd464ef1d09e"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--skip_images", action="store_true")
    args = ap.parse_args()

    from datasets import load_dataset

    ds = load_dataset(REPO, split="validation", revision=REVISION)
    rows = []
    for r in ds:
        info = json.loads(r["raw_image_info"])
        for s in json.loads(r["raw_sentences"]):
            rows.append({"sent_id": s["sent_id"], "ref_id": r["ref_id"], "image": r["image_path"], "sent": s["sent"],
                         "bbox": list(r["bbox"]), "height": info["height"], "width": info["width"]})
    if len(rows) != 10834 or len({r["sent_id"] for r in rows}) != 10834 or len({r["image"] for r in rows}) != 1500:
        raise ValueError("Unexpected RefCOCO validation split")
    sizes = {}
    for row in rows:
        rel = Path(row["image"])
        size = row["width"], row["height"]
        if sizes.setdefault(row["image"], size) != size or min(size) <= 0:
            raise ValueError(f"Inconsistent COCO dimensions: {rel}")
        if rel.is_absolute() or ".." in rel.parts or rel.suffix.lower() != ".jpg":
            raise ValueError(f"Invalid COCO path {rel}")
    out = os.path.join(args.data_root, "refcoco", "refcoco_val.jsonl")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".part", "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    os.replace(out + ".part", out)
    images = sorted({row["image"] for row in rows})
    print(f"{len(rows)} expressions, {len(images)} images -> {out}")

    if args.skip_images:
        return
    for i, rel in enumerate(images):
        dst = os.path.join(args.data_root, rel)
        if os.path.isfile(dst):
            with Image.open(dst) as im:
                if im.size != sizes[rel]:
                    raise ValueError(f"COCO size mismatch: {rel}")
                im.load()
            continue
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        url = "https://s3.amazonaws.com/images.cocodataset.org/train2014/" + os.path.basename(rel)
        for attempt in range(4):
            try:
                with urllib.request.urlopen(url, timeout=60) as resp, open(dst + ".part", "wb") as f:
                    f.write(resp.read())
                with Image.open(dst + ".part") as im:
                    if im.size != sizes[rel]:
                        raise ValueError(f"COCO size mismatch: {rel}")
                    im.load()
                os.replace(dst + ".part", dst)
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(2 ** attempt)
        if i % 100 == 0:
            print(f"images {i}/{len(images)}", flush=True)


if __name__ == "__main__":
    main()
