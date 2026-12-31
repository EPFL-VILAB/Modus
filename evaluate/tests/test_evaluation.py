"""Offline regression tests. Run from the MODUS root with unittest discovery."""
import contextlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image
import yaml

from evaluate import run
from evaluate.benchmarks import dense, refcoco, mmmu
from evaluate.common import shard_indices
from evaluate.geneval_scorer.summary_scores import summarize, TAGS
from evaluate.geneval_scorer.validate import validate
from evaluate.integrity import (atomic_path, begin_shard, check_complete, coverage,
                                read_json, shard_files, write_json)


class OfflineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "out"
        self.out.mkdir()
        self.ckpt = self.base / "ckpt"
        self.ckpt.mkdir()
        (self.ckpt / "model.safetensors").write_bytes(b"mock")
        self.modal = self.base / "modal.yaml"
        self.modal.write_text("mode: test")
        self.args = SimpleNamespace(output_dir=str(self.out), data_root=str(self.base),
                                    checkpoint=self.ckpt, shard=(0, 1), resume=False, limit=0,
                                    modality_config=self.modal, no_cuda=True,
                                    marigold_dir=str(self.base / "marigold"))
        self.cfg = {"benchmark": "mmmu"}

    def test_configs(self):
        files = list(Path("evaluate/configs").glob("*.yaml"))
        self.assertEqual(len(files), 5)
        for path in files:
            cfg = yaml.safe_load(path.read_text())
            self.assertTrue(callable(run.get_module(cfg["benchmark"]).generate))

    def test_disjoint_shards(self):
        for n in (1, 3, 4, 16):
            ids = [j for i in range(n) for j in shard_indices(10834, (i, n))]
            coverage(ids, range(10834), "shards")

    def test_cli_rejects_bad_shards(self):
        for value in ("1/1", "0/0", "0", "0/2/3", "-1/3"):
            with patch.object(sys, "argv", ["run", "generate", "--shard="+value, "--config",
                                            "unused", "--data_root", ".", "--output_dir", "."]), \
                    contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                run.main()

    def test_interrupted_write(self):
        target = self.out / "sample.png"
        with self.assertRaises(RuntimeError):
            with atomic_path(target) as tmp:
                tmp.write_bytes(b"incomplete")
                raise RuntimeError
        self.assertFalse(target.exists())
        self.assertEqual(list(self.out.iterdir()), [])

    def test_resume(self):
        self.assertTrue(begin_shard(self.args, self.cfg))
        with self.assertRaises(ValueError):
            begin_shard(self.args, self.cfg)
        self.args.resume = True
        self.assertTrue(begin_shard(self.args, self.cfg))
        (self.out / ".done-0").touch()
        self.assertFalse(begin_shard(self.args, self.cfg))
        check_complete(self.out, self.cfg, self.args.data_root)
        with self.assertRaises(ValueError):
            check_complete(self.out, {"benchmark": "geneval"})
        with self.assertRaises(ValueError):
            begin_shard(self.args, {**self.cfg, "seed": 1})
        (self.ckpt / "model.safetensors").write_bytes(b"changed model")
        with self.assertRaises(ValueError):
            begin_shard(self.args, self.cfg)

    def test_untracked_results(self):
        (self.out / "score.json").touch()
        with self.assertRaises(ValueError):
            begin_shard(self.args, self.cfg)

    def test_missing_shard(self):
        self.args.shard = (0, 2)
        begin_shard(self.args, self.cfg)
        (self.out / ".done-0").touch()
        with self.assertRaises(ValueError):
            check_complete(self.out)

    def test_smoke_never_scored(self):
        self.args.limit = 1
        begin_shard(self.args, self.cfg)
        (self.out / ".done-0").touch()
        with self.assertRaises(ValueError):
            check_complete(self.out)

    def test_stale_files(self):
        begin_shard(self.args, self.cfg)
        for f in ("prediction_shard0_of_1.json", "prediction_shard0_of_2.json"):
            write_json({}, self.out / f)
        with self.assertRaises(ValueError):
            shard_files(self.out, "prediction_shard")

    def test_duplicate_key(self):
        p = self.out / "predictions.json"
        p.write_text('{"a":"A","a":"B"}')
        with self.assertRaises(ValueError):
            read_json(p)

    def test_missing_mmmu_answers(self):
        begin_shard(self.args, self.cfg)
        write_json({"one": "A"}, self.out / "prediction_shard0_of_1.json")
        write_json({str(i): "A" for i in range(900)}, self.base / "mmmu/answer_dict_val.json")
        with self.assertRaises(ValueError):
            mmmu.score(self.cfg, self.args)
        self.assertFalse((self.out / "score.json").exists())

    def test_refcoco_recompute_and_duplicates(self):
        begin_shard(self.args, {"benchmark": "refcoco"})
        gt = dict(sent_id=1, bbox=[0, 0, 640, 480], width=640, height=480)
        pred = dict(idx=0, sent_id=1, gt_bbox=gt["bbox"], iou=0,
                    answer="<|x1_000|><|y1_000|><|x2_999|><|y2_999|>")
        path = self.out / "predictions_shard0_of_1.json"
        with patch.object(refcoco, "load_rows", return_value=[gt]):
            write_json([pred], path)
            self.assertEqual(refcoco.score({}, self.args)["accuracy"], 100)
            for rows in ([], [pred, pred], [dict(pred, sent_id=2)]):
                write_json(rows, path)
                with self.assertRaises(ValueError):
                    refcoco.score({}, self.args)

    def test_relative_marigold_paths(self):
        for dataset, target, field in [("diode", "depth", "abs_relative_difference"),
                                       ("nyuv2_normals", "normal", "mean_angular_error")]:
            with tempfile.TemporaryDirectory(dir=".") as tmp:
                root = Path(tmp)
                self.args.data_root = tmp
                self.args.output_dir = str(root / "out")
                rel = Path("sub/unit.png")
                image = root / dense.DATASETS[dataset]["images"] / rel
                image.parent.mkdir(parents=True)
                Image.new("RGB", (3, 2)).save(image)
                path = root / "out/npy/unit.npy"
                path.parent.mkdir(parents=True)
                np.save(path, np.zeros((2, 3) if target == "depth" else (3, 2, 3)))

                def fake_metric(cmd, cwd, check):
                    for key in ("--base_data_dir", "--prediction_dir", "--output_dir"):
                        self.assertTrue(Path(cmd[cmd.index(key)+1]).is_absolute())
                    self.assertTrue(check)
                    self.assertIn("--no_cuda", cmd)
                    report = Path(cmd[cmd.index("--output_dir")+1])/"eval_metrics.txt"
                    name = "unit.npy" if target == "depth" else "sub/unit.png"
                    (report.parent / "per_sample_metrics.csv").write_text(f"filename,{field}\n{name},0.25\n")
                    report.write_text(f"with samples in: metadata\n-----\n{field} test\n0.25 1.0\n-----\n")

                with patch.object(dense, "split_files", return_value=[(rel, path)]), \
                        patch.object(dense.subprocess, "run", side_effect=fake_metric):
                    cfg = {"dataset": dataset, "target": target}
                    self.assertEqual(dense.score(cfg, self.args)[field], .25)
                    path.unlink()
                    with self.assertRaises(ValueError):
                        dense.score(cfg, self.args)

    def test_geneval_order_and_count(self):
        prompts = [dict(tag=TAGS[i%6], prompt=str(i)) for i in range(553)]
        rows = [dict(tag=m["tag"], metadata=json.dumps(m), correct=i%6==0,
                     filename=f"/images/{i:05}/samples/{j:05}.png")
                for i, m in enumerate(prompts) for j in range(4)]
        with contextlib.redirect_stdout(io.StringIO()):
            result = summarize(rows[::-1], prompts)
            self.assertAlmostEqual(result["overall"], 1/6)
            self.assertEqual(list(result["scores"]), list(TAGS))
            with self.assertRaises(ValueError):
                summarize(rows[1:], prompts)
            with self.assertRaises(ValueError):
                summarize(rows[1:]+[rows[1]], prompts)

    def test_geneval_missing_prompts(self):
        begin_shard(self.args, {"benchmark": "geneval", "num_images": 4})
        (self.out / ".done-0").touch()
        (self.out / "images").mkdir()
        write_json([dict(tag=TAGS[i%6]) for i in range(553)], self.out / "prompts.json")
        with self.assertRaises(ValueError):
            validate(self.out / "images")

    def test_launcher(self):
        # Simulate Python workers without a CUDA installation.
        exe = self.base / "python"
        exe.write_text("""#!/bin/bash
if [[ "$1" == "-c" ]]; then echo mmmu; exit 0; fi
if [[ "$3" == score ]]; then touch "$TRACE/scored"; exit 0; fi
echo "$@" > "$TRACE/gpu-$CUDA_VISIBLE_DEVICES"
if [[ "$CUDA_VISIBLE_DEVICES" == "$FAIL" ]]; then exit 17; fi
exit 0
""")
        exe.chmod(0o755)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="3,7", NUM_GPUS="2",
                   TRACE=str(self.base), PATH=str(self.base)+":"+os.environ["PATH"])
        cmd = ["bash", "evaluate/scripts/run_benchmark.sh", "cfg", "data", str(self.out)]
        def launch(**extra):
            return subprocess.run(cmd, env={**env, **extra}, capture_output=True, text=True)
        self.assertNotEqual(launch(FAIL="7").returncode, 0)
        self.assertFalse((self.base / "scored").exists())
        self.assertIn("--shard 0/2", (self.base / "gpu-3").read_text())
        self.assertIn("--shard 1/2", (self.base / "gpu-7").read_text())
        self.assertNotEqual(launch(NUM_GPUS="3").returncode, 0)
        self.assertNotEqual(launch(CUDA_VISIBLE_DEVICES="").returncode, 0)
        self.assertEqual(launch(FAIL="").returncode, 0)
        self.assertTrue((self.base / "scored").is_file())

    def test_launcher_rejects_bad_visible_devices(self):
        exe = self.base / "python"
        exe.write_text("#!/bin/bash\nexit 0\n")
        exe.chmod(0o755)
        for devices in ["0,0", "1,,2", "0,-1", "3,"]:
            with self.subTest(devices=devices):
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=devices, NUM_GPUS="2",
                           PATH=str(self.base) + os.pathsep + os.environ["PATH"])
                result = subprocess.run(["bash", "evaluate/scripts/run_benchmark.sh",
                                         "cfg", "data", str(self.out)], env=env, capture_output=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertFalse((self.out / "logs").exists())
