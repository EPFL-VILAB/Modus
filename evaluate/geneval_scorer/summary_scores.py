# Copyright (c) 2023 Dhruba Ghosh
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: MIT
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2025-05-20.
#
# Original file was released under MIT, with the full license text
# available at https://github.com/djghosh13/geneval/blob/main/LICENSE.
#
# This modified file is released under the same license.

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

if __package__ in (None, ""):
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from evaluate.geneval_scorer.validate import TAGS, load_prompts
from evaluate.integrity import coverage, write_json


def summarize(rows, prompts):
    if len(prompts) != 553:
        raise ValueError("Expected 553 reference prompts")
    expected = {f"{i:05}/samples/{n:05}.png": meta
                for i, meta in enumerate(prompts) for n in range(4)}
    names = ["/".join(Path(r["filename"]).parts[-3:]) for r in rows]
    coverage(names, expected, "GenEval images")
    by_task = defaultdict(list)
    hits = Counter()
    for name, r in zip(names, rows):
        meta = expected[name]
        if json.loads(r["metadata"]) != meta or r["tag"] != meta["tag"] or type(r["correct"]) is not bool:
            raise ValueError(f"Invalid result for {name}")
        by_task[r["tag"]].append(r["correct"])
        hits[name.split("/")[0]] += int(r["correct"])
    coverage(by_task, TAGS, "GenEval tasks")
    scores = {tag: mean(by_task[tag]) for tag in TAGS}
    result = {"benchmark": "geneval", "images": len(rows), "prompts": len(prompts),
              "scores": scores, "overall": mean(scores.values())}
    print(f"Total images: {len(rows)}\nTotal prompts: {len(prompts)}")
    print(f"% correct images: {mean(r['correct'] for r in rows):.2%}")
    print(f"% correct prompts: {mean(v > 0 for v in hits.values()):.2%}")
    for tag in TAGS:
        print(f"{tag:<16} = {scores[tag]:.2%} ({sum(by_task[tag])} / {len(by_task[tag])})")
    print(f"Overall score (avg. over tasks): {result['overall']:.5f}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("filename", type=Path)
    parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    path = args.filename
    with path.open() as f:
        result = summarize([json.loads(line) for line in f], load_prompts(path.parent, args.reference))
    values = [result["scores"][tag] for tag in TAGS] + [result["overall"]]
    table = "SO TO CT CL POS ATTR ALL\n" + " ".join(f"{v:.2f}" for v in values) + "\n"
    print(table)
    (path.parent / "geneval_results.txt").write_text(table)
    write_json(result, path.parent / "score.json")
