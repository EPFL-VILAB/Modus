"""MMMU validation: generation (sharded) and scoring with the MMMU scorer from BAGEL / InternVL."""
import ast
import glob
import os
import re
import subprocess
import sys

from PIL import Image

from evaluate.common import call, instruction_flags, log, resize_image, seed_all, shard_indices
from evaluate.integrity import coverage, read_json, shard_files, write_json

MMMU_REPO = "MMMU/MMMU"
MMMU_REVISION = "876ce5cb130f7f7e290ce4d9984357737d4db5cf"
LETTERS = "ABCDEFGHIJKLM"


def load_data(data_root):
    """All 30 subjects, validation split. Uses local parquet files if <data_root>/mmmu/<Subject>/ exists, else the Hub."""
    from datasets import concatenate_datasets, load_dataset

    from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG

    local = os.path.join(data_root, "mmmu")
    parts = []
    for subject in CAT_SHORT2LONG.values():
        files = sorted(glob.glob(os.path.join(local, subject, "validation-*.parquet")))
        if files:
            parts.append(load_dataset("parquet", data_files={"validation": files}, split="validation"))
        else:
            parts.append(load_dataset(MMMU_REPO, subject, split="validation", revision=MMMU_REVISION))
    return concatenate_datasets(parts)


def build_item(row, cfg):
    from data.data_utils import pil_img2rgb

    from evaluate.mmmu_scorer.data_utils import process_single_sample

    data = process_single_sample(row)
    question = data["question"].strip()
    choices = ast.literal_eval(data["options"])  # stored as a Python list literal in the dataset
    options = {LETTERS[i]: c.strip() for i, c in enumerate(choices)}
    choice_txt = "\n".join(f"{k}. {v}" for k, v in options.items())

    upscale = cfg.get("upscale", 1)
    images = []
    for idx, im in enumerate(data["image"]):
        if im is None:
            continue
        if upscale != 1 and idx == 0:
            im = im.resize((int(im.width * upscale), int(im.height * upscale)), Image.BILINEAR)
        images.append(pil_img2rgb(resize_image(im, cfg.get("resize"))))

    prompt = cfg["mc_prompt"] if data["question_type"] == "multiple-choice" else cfg["open_prompt"]
    if choice_txt:
        question += "\n" + choice_txt
    question = (question + "\n" + prompt).strip()
    return data["id"], question, images, options


def post_process(pred, options):
    """Map the generated text to an option letter (same rule as BAGEL's evaluate_mmmu.py)."""
    pred = pred.strip()
    if len(pred) == 1:
        return pred
    if len(pred) == 0:
        return "C"
    if pred[0] in options:
        return pred[0]
    for k, v in options.items():
        if v in pred:
            return k
    return pred


def generate(inferencer, cfg, args):
    ds = load_data(args.data_root)
    if len(ds) != 900:
        raise ValueError(f"Expected 900 MMMU validation questions, got {len(ds)}")
    idx = shard_indices(len(ds), args.shard, args.limit)
    seed_all(cfg.get("seed", 0))
    preds, raw = {}, {}
    for c, i in enumerate(idx):
        data_id, question, images, options = build_item(ds[i], cfg)
        if data_id in preds:
            raise ValueError(f"Repeated MMMU question: {data_id}")
        hyper = dict(
            max_think_token_n=cfg.get("max_new_tokens", 10),
            do_sample=cfg.get("do_sample", False),
            text_temperature=cfg.get("text_temperature", 0.3),
            modality_type_dict={"condition": ["image"] * len(images) + ["text"], "target": ["text"]},
            **instruction_flags(cfg),
        )
        out = call(inferencer, hyper, image=images, text=question, understanding_output=True)
        text = out.get("text", "") or ""
        raw[data_id] = text
        preds[data_id] = text if not options else post_process(text, options)
        if c % 100 == 0:
            log(f"mmmu {c}/{len(idx)} {data_id}: {text[:40]!r}")
    tag = f"{args.shard[0]}_of_{args.shard[1]}"
    write_json(preds, os.path.join(args.output_dir, f"prediction_shard{tag}.json"))
    write_json(raw, os.path.join(args.output_dir, f"raw_output_shard{tag}.json"))


def score(cfg, args):
    dest = getattr(args, "score_dir", None) or args.output_dir
    preds = {}
    for f in shard_files(args.output_dir, "prediction_shard"):
        part = read_json(f)
        if preds.keys() & part.keys():
            raise ValueError("Repeated MMMU question across shards")
        preds.update(part)
    answers = os.path.join(args.data_root, "mmmu", "answer_dict_val.json")
    reference = read_json(answers)
    if len(reference) != 900:
        raise ValueError("Expected 900 MMMU validation questions")
    coverage(preds, reference, "MMMU questions")
    pred_path = os.path.join(dest, "prediction.json")
    write_json(preds, pred_path)
    subprocess.run([sys.executable, "-m", "evaluate.mmmu_scorer.main_eval_only", "--output_path", pred_path,
                    "--answer_path", answers, "--out-dir", dest], check=True, stdout=subprocess.DEVNULL)
    with open(os.path.join(dest, "results.txt")) as f:
        lines = f.readlines()
    for line in lines:
        m = re.match(r"Overall: num=(\d+), acc=([0-9.]+)", line.strip())
        if m and int(m.group(1)) == len(reference):
            result = {"benchmark": "mmmu", "num_questions": int(m.group(1)), "accuracy": round(float(m.group(2)) * 100, 1)}
            write_json(result, os.path.join(dest, "score.json"))
            return result
    raise RuntimeError("no overall accuracy in results.txt")
