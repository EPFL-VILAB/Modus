"""Check the reference protocol before running the expensive object detector."""
import json
from collections import Counter
from pathlib import Path
from PIL import Image
from evaluate.integrity import check_complete, coverage, read_json

TASK_COUNTS = {"single_object": 80, "two_object": 99, "counting": 80,
               "colors": 94, "position": 100, "color_attr": 100}
TAGS = tuple(TASK_COUNTS)


def check_prompts(prompts):
    if (Counter(m["tag"] for m in prompts) != TASK_COUNTS or
            len({m["prompt"] for m in prompts}) != 553 or
            any(not m["prompt"].strip() or not m["include"] for m in prompts)):
        raise ValueError("Expected 553 distinct GenEval prompts with the reference task counts")


def load_prompts(root, reference=None):
    saved = Path(root) / "prompts.json"
    if saved.is_file():
        prompts = read_json(saved)
        if reference is not None:
            with Path(reference).open() as f:
                if [json.loads(line) for line in f] != prompts:
                    raise ValueError("Saved prompts differ from the GenEval reference")
        return prompts
    if (Path(root) / "run.json").exists():
        raise ValueError("Generation did not produce prompts.json")
    path = Path(reference or "data/eval/geneval/evaluation_metadata_long.jsonl")
    with path.open() as f:
        return [json.loads(line) for line in f]


def validate(images, reference=None):
    images = Path(images).resolve()
    root = images.parent
    run = check_complete(root)
    cfg = run["config"]
    if images.name != "images" or cfg["benchmark"] != "geneval" or cfg["num_images"] != 4:
        raise ValueError("Expected GenEval images directory with four samples per prompt")
    prompts = load_prompts(root, reference)
    check_prompts(prompts)
    coverage([p.name for p in images.iterdir() if p.is_dir() and p.name.isdigit()],
             [f"{i:05}" for i in range(len(prompts))], "GenEval prompt directories")
    for i, meta in enumerate(prompts):
        folder = images / f"{i:05}"
        if read_json(folder / "metadata.jsonl") != meta:
            raise ValueError(f"Unexpected metadata in {folder}")
        files = list((folder / "samples").glob("*.png"))
        coverage([p.name for p in files], [f"{j:05}.png" for j in range(4)], str(folder))
        for p in files:
            with Image.open(p) as image:
                image.verify()
    return prompts


if __name__ == "__main__":
    import argparse
    from evaluate.integrity import write_json
    parser = argparse.ArgumentParser()
    parser.add_argument("images", type=Path)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    prompts = validate(args.images, args.reference)
    if args.export:
        write_json(prompts, args.export)
