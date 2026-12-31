"""Small synthetic inputs for the actual generate and score entry points, without a model."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from types import SimpleNamespace

import numpy as np
from PIL import Image

from evaluate import run
from evaluate.geneval_scorer.validate import TASK_COUNTS
from evaluate.benchmarks import dense, geneval, mmmu, refcoco
from evaluate.integrity import read_json, write_json


class PipelineTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        model = self.root / "model"
        model.mkdir()
        (model / "weights").write_bytes(b"mock model")
        self.modal = self.root / "modal.yaml"
        self.modal.write_text("target: test\n")
        fake = SimpleNamespace(pil_img2rgb=lambda im: im.convert("RGB"))
        for mock in (patch.dict(sys.modules, {"data.data_utils": fake}),
                     patch.object(run, "load_inferencer", return_value=None)):
            mock.start()
            self.addCleanup(mock.stop)

    def cli(self, name, step, *extra):
        args = ["evaluate.run", step, "--output_dir", str(self.root / name),
                "--config", f"evaluate/configs/{name}.yaml", "--data_root", str(self.root / "input"),
                "--checkpoint", str(self.root / "model"), "--modality_config", str(self.modal), *extra]
        with patch.object(sys, "argv", args):
            run.main()

    def test_mmmu_two_workers(self):
        from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG
        ids = [f"validation_{sub}_{i}" for sub in CAT_SHORT2LONG.values() for i in range(30)]
        answers = {k: {"ground_truth": "A", "question_type": "multiple-choice"} for k in ids}
        write_json(answers, self.root / "input/mmmu/answer_dict_val.json")
        with patch.object(mmmu, "seed_all"), patch.object(mmmu, "load_data", return_value=ids), \
                patch.object(mmmu, "build_item", side_effect=lambda k, c: (k, "?", [], {"A": "yes"})), \
                patch.object(mmmu, "call", return_value={"text": "A"}):
            self.cli("mmmu", "generate", "--shard", "0/2")
            with self.assertRaises(ValueError):
                self.cli("mmmu", "score")
            self.cli("mmmu", "generate", "--shard", "1/2")
            self.cli("mmmu", "score")
        score = read_json(self.root / "mmmu/score.json")
        self.assertEqual((score["accuracy"], score["num_questions"]), (100., 900))

    def test_refcoco_square_and_score(self):
        rows = [dict(sent_id=5, bbox=[0, 0, 10, 6], width=10, height=6, image="x.jpg", sent="frame")]
        (self.root / "input").mkdir()
        Image.new("RGB", (10, 6)).save(self.root / "input/x.jpg")
        with patch.object(refcoco, "seed_all"), patch.object(refcoco, "load_rows", return_value=rows), \
                patch.object(refcoco, "call", return_value={"text": "<|x1_000|><|y1_000|><|x2_999|><|y2_999|>"}) as infer:
            self.cli("refcoco", "generate")
            self.assertEqual(infer.call_args.kwargs["image"].size, (512, 512))
            self.cli("refcoco", "score")
            self.assertEqual(read_json(self.root / "refcoco/score.json")["accuracy"], 100.)

    def test_dense_smoke(self):
        for name, dataset, shape in (("diode_depth", "diode", (6, 10)),
                                     ("nyuv2_normals", "nyuv2_normals", (3, 6, 10))):
            image = self.root / "input" / dense.DATASETS[dataset]["images"] / "test.png"
            image.parent.mkdir(parents=True)
            Image.new("RGB", (10, 6)).save(image)
            target = self.root/name / "npy/test.npy"
            with patch.object(dense, "split_files", return_value=[("test.png", target)]), \
                    patch.object(dense, "seed_all"), \
                    patch.object(dense, "call", return_value={"image": Image.new("RGB", (5, 3))}):
                self.cli(name, "generate", "--limit", "1")
                self.assertEqual(np.load(target).shape, shape)
                (self.root / name / ".done-0").unlink()
                np.save(target, np.full(shape, np.nan))
                self.cli(name, "generate", "--limit", "1", "--resume")
                self.assertTrue(np.isfinite(np.load(target)).all())
                with self.assertRaises(ValueError):
                    self.cli(name, "score")

    def test_geneval_smoke_resume(self):
        meta = self.root / "input/geneval/evaluation_metadata_long.jsonl"
        meta.parent.mkdir(parents=True)
        prompts = [dict(tag=tag, prompt=f"{tag} {i}", include=[{"class": "truck", "count": 1}])
                   for tag, count in TASK_COUNTS.items() for i in range(count)]
        meta.write_text("".join(json.dumps(m) + "\n" for m in prompts))
        with patch.object(geneval, "seed_all") as seed, \
                patch.object(geneval, "call", return_value={"image": Image.new("RGB", (5, 3))}):
            self.cli("geneval", "generate", "--limit", "1")
            self.cli("geneval", "generate", "--limit", "1", "--resume")
            self.assertEqual([a.args[0] for a in seed.call_args_list], [0, 1, 2, 3])
            files = sorted((self.root / "geneval").rglob("*.png"))
            self.assertEqual(len(files), 4)
            # Simulate a worker interrupted before committing the completion marker.
            (self.root / "geneval/.done-0").unlink()
            files[1].unlink()
            files[2].write_bytes(b"truncated")
            self.cli("geneval", "generate", "--limit", "1", "--resume")
            self.assertEqual([a.args[0] for a in seed.call_args_list], [0, 1, 2, 3, 1, 2])
            for path in files:
                with Image.open(path) as image:
                    image.verify()

    def test_reject_wrong_image_dimensions(self):
        rows = [dict(sent_id=5, bbox=[0, 0, 4, 3], width=10, height=6, image="x.jpg", sent="frame")]
        (self.root / "input").mkdir()
        Image.new("RGB", (6, 10)).save(self.root / "input/x.jpg")
        with patch.object(refcoco, "seed_all"), patch.object(refcoco, "load_rows", return_value=rows):
            with self.assertRaisesRegex(ValueError, "size mismatch"):
                self.cli("refcoco", "generate")
        self.assertFalse((self.root / "refcoco/.done-0").exists())

    def test_reject_duplicate_mmmu_question(self):
        with patch.object(mmmu, "seed_all"), patch.object(mmmu, "load_data", return_value=["id"] * 900), \
                patch.object(mmmu, "build_item", return_value=("id", "?", [], {})), \
                patch.object(mmmu, "call", return_value={"text": "A"}):
            with self.assertRaisesRegex(ValueError, "Repeated MMMU"):
                self.cli("mmmu", "generate")
        self.assertFalse((self.root / "mmmu/.done-0").exists())
