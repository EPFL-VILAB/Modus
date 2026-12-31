"""Evaluate the released MODUS checkpoint on one benchmark.

Run from the repository root.

  # generate (one process per GPU; split the work with --shard i/k)
  python -m evaluate.run generate --config evaluate/configs/mmmu.yaml --data_root data/eval --output_dir outputs/mmmu --shard 0/1
  # score (after all shards are done)
  python -m evaluate.run score --config evaluate/configs/mmmu.yaml --data_root data/eval --output_dir outputs/mmmu

evaluate/scripts/run_benchmark.sh does both steps on all GPUs of one machine.
"""
import argparse
import json
import os
import time
from pathlib import Path

from evaluate.integrity import check_complete, shard_writer

import yaml

from evaluate.common import load_inferencer, log


def get_module(name):
    from evaluate.benchmarks import dense, geneval, mmmu, refcoco

    return {"mmmu": mmmu, "refcoco": refcoco, "dense": dense, "geneval": geneval}[name]


def main():
    ap = argparse.ArgumentParser(allow_abbrev=False, description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["generate", "score"])
    ap.add_argument("--config", required=True, help="one of evaluate/configs/*.yaml")
    ap.add_argument("--data_root", required=True, help="folder prepared as described in evaluate/README.md")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--shard", default="0/1", help="i/k: this process handles items i, i+k, i+2k, ...")
    ap.add_argument("--checkpoint", default="models/modus", help="folder with the released checkpoint")
    ap.add_argument("--modality_config", default="conf/modalities/instruction_16mod_stage2.yaml")
    ap.add_argument("--marigold_dir", default="third_party/Marigold", help="Marigold checkout (depth / normals only)")
    ap.add_argument("--no_cuda", action="store_true", help="run the Marigold metric on CPU")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items of the shard (quick check; scoring is disabled)")
    ap.add_argument("--score_dir", help="write scores separately, leaving predictions untouched")
    ap.add_argument("--resume", action="store_true", help="resume the same run, including shard count")
    args = ap.parse_args()
    try:
        i, n = map(int, args.shard.split("/"))
        if not 0 <= i < n <= 65536 or args.limit < 0:
            raise ValueError
    except ValueError:
        ap.error("require --shard i/k with 0 <= i < k <= 65536 and --limit >= 0")
    args.shard = (i, n)
    for name in ("data_root", "output_dir", "marigold_dir"):
        setattr(args, name, os.path.abspath(getattr(args, name)))
    cfg = yaml.safe_load(Path(args.config).read_text())
    module = get_module(cfg["benchmark"])
    root = Path(args.output_dir)
    if args.step == "generate":
        if args.score_dir:
            ap.error("--score_dir applies only to score")
        root.mkdir(parents=True, exist_ok=True)
        with shard_writer(args, cfg) as active:
            if not active:
                log(f"shard {i}/{n} already complete")
                return
            t0 = time.time()
            inferencer = load_inferencer(args.checkpoint, args.modality_config)
            log(f"model loaded in {(time.time() - t0) / 60:.1f} min")
            module.generate(inferencer, cfg, args)
        log(f"shard {i}/{n} done in {(time.time() - t0) / 60:.1f} min")
    else:
        if args.limit:
            ap.error("--limit applies only to generate")
        check_complete(root, cfg, args.data_root, args.marigold_dir)
        default_dir = root if (root / "run.json").exists() else root / "rescored"
        args.score_dir = os.path.abspath(args.score_dir or default_dir)
        Path(args.score_dir).mkdir(parents=True, exist_ok=True)
        log(f"scoring in {args.score_dir}")
        print(json.dumps(module.score(cfg, args), indent=1))


if __name__ == "__main__":
    main()
