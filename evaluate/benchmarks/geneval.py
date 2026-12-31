"""GenEval: image generation (sharded). Scoring runs in a separate environment, see scripts/score_geneval.sh."""
import json
import os

import numpy as np
from PIL import Image

from evaluate.integrity import atomic_path, read_json, write_json
from evaluate.geneval_scorer.validate import check_prompts
from evaluate.common import call, instruction_flags, log, seed_all, shard_indices


def generate(inferencer, cfg, args):
    """Writes <out>/images/<prompt index>/{metadata.jsonl, samples/0000N.png}, the layout the GenEval scorer reads."""
    meta_file = os.path.join(args.data_root, "geneval", "evaluation_metadata_long.jsonl")
    with open(meta_file) as f:
        meta = [json.loads(line) for line in f]
    check_prompts(meta)
    if args.shard[0] == 0:
        saved_prompts = os.path.join(args.output_dir, "prompts.json")
        if os.path.isfile(saved_prompts) and read_json(saved_prompts) != meta:
            raise ValueError("Saved prompts differ from the GenEval reference")
        write_json(meta, saved_prompts)
    n_img, res = cfg["num_images"], cfg["resolution"]
    for c, j in enumerate(shard_indices(len(meta), args.shard, args.limit)):
        sample_dir = os.path.join(args.output_dir, "images", f"{j:0>5}", "samples")
        metadata = os.path.join(os.path.dirname(sample_dir), "metadata.jsonl")
        os.makedirs(sample_dir, exist_ok=True)
        if os.path.isfile(metadata):
            if read_json(metadata) != meta[j]:
                raise ValueError(f"Prompt changed at index {j}")
        else:
            write_json(meta[j], metadata)
        for n in range(n_img):
            path = os.path.join(sample_dir, f"{n:05}.png")
            if os.path.isfile(path):
                try:
                    with Image.open(path) as saved:
                        saved.verify()
                    continue
                except (OSError, SyntaxError, ValueError):
                    log(f"Regenerating unreadable sample {path}")
            seed_all(cfg.get("seed", 0) + 1000 * j + n)
            hyper = dict(
                cfg_text_scale=cfg["cfg_text_scale"], cfg_img_scale=cfg.get("cfg_img_scale", 2.0),
                cfg_interval=cfg["cfg_interval"], timestep_shift=cfg["timestep_shift"],
                num_timesteps=cfg["num_timesteps"], cfg_renorm_min=cfg["cfg_renorm_min"],
                cfg_renorm_type=cfg["cfg_renorm_type"], image_shapes=(res, res),
                modality_type_dict={"condition": ["caption"], "target": "rgb"},
                **instruction_flags(cfg),
            )
            img = call(inferencer, hyper, text=meta[j]["prompt"])["image"]
            if isinstance(img, (list, tuple)):
                img = img[-1]
            if isinstance(img, np.ndarray):
                img = Image.fromarray(img)
            box = img.getbbox()  # crop the border, as BAGEL's gen_images_mp.py does
            with atomic_path(path) as tmp:
                (img.crop(box) if box else img).save(tmp, format="PNG")
        if c % 10 == 0:
            log(f"geneval prompt {j} done")


def score(cfg, args):
    raise SystemExit("GenEval is scored in its own environment: bash evaluate/scripts/score_geneval.sh <output_dir>/images")
