# Copyright (c) 2023 OpenGVLab
# Copyright (c) 2025 Bytedance Ltd. and/or its affiliates.
# SPDX-License-Identifier: MIT
#
# This file has been modified by ByteDance Ltd. and/or its affiliates. on 2025-05-20.
#
# Original file was released under MIT, with the full license text
# available at https://github.com/OpenGVLab/InternVL/blob/main/LICENSE.
#
# This modified file is released under the same license.

"""Parse and evaluate"""
import json
from collections import defaultdict
from pathlib import Path
from argparse import ArgumentParser

from .data_utils import CAT_SHORT2LONG, DOMAIN_CAT2SUB_CAT
from .eval_utils import calculate_ins_level_acc, evaluate, parse_open_response

if __name__ == '__main__':

    parser = ArgumentParser()
    parser.add_argument('--output_path', type=str, default='./example_outputs/qwen_vl/total_val_output.json',
                        help='The path to model output file.')
    parser.add_argument('--answer_path', type=str, default='./answer_dict_val.json', help='Answer file path.')
    parser.add_argument('--out-dir', type=str, default='results')
    args = parser.parse_args()

    with open(args.output_path) as f:
        predictions = json.load(f)
    with open(args.answer_path) as f:
        answers = json.load(f)

    by_subject = defaultdict(list)
    for question_id, prediction in predictions.items():
        subject = "_".join(question_id.split("_")[1:-1])
        answer = answers[question_id]
        question_type = answer["question_type"]
        if question_type != "multiple-choice":
            prediction = parse_open_response(prediction)
        by_subject[subject].append({
            "id": question_id,
            "question_type": question_type,
            "answer": answer["ground_truth"],
            "parsed_pred": prediction,
        })

    evaluation_result = {}
    for subject in CAT_SHORT2LONG.values():
        if subject in by_subject:
            samples = by_subject[subject]
            _, metrics = evaluate(samples)
            evaluation_result[subject] = {**metrics, "num_example": len(samples)}

    output = Path(args.out_dir) / "results.txt"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w") as writer:
        def write_result(label, count, accuracy):
            writer.write(f"{label}: num={count}, acc={round(accuracy, 3)}\n")

        for domain, subjects in DOMAIN_CAT2SUB_CAT.items():
            group = {k: evaluation_result[k] for k in subjects if k in evaluation_result}
            count = sum(m["num_example"] for m in group.values())
            write_result("Overall-" + domain, count, calculate_ins_level_acc(group))
            for subject, metrics in group.items():
                write_result(subject, metrics["num_example"], metrics["acc"])

        total = sum(m["num_example"] for m in evaluation_result.values())
        write_result("Overall", total, calculate_ins_level_acc(evaluation_result))
