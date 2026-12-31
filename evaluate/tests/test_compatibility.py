"""Read archived runs, reject mixed shards, and tolerate additional manifest fields."""
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import yaml

from evaluate import integrity
from evaluate.geneval_scorer.validate import load_prompts


class CompatibilityTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "outputs"
        self.root.mkdir()
        self.cfg = Path("evaluate/configs/mmmu.yaml")
        self.config = yaml.safe_load(self.cfg.read_text())
        self.args = SimpleNamespace(output_dir=self.root, data_root=self.base / "data",
                                    shard=(0, 1), resume=False, limit=0,
                                    modality_config=self.cfg, checkpoint=self.base / "model")
        self.args.checkpoint.mkdir()
        (self.args.checkpoint / "file").write_text("ckpt")

    def legacy(self):
        (self.root / "config_used.yaml").write_text(self.cfg.read_text())

    def test_legacy_readonly_generation(self):
        self.legacy()
        with self.assertRaises(ValueError):
            integrity.begin_shard(self.args, self.config)
        self.assertEqual([p.name for p in self.root.iterdir()], ["config_used.yaml"])

    def test_legacy_mixed_shard_families(self):
        self.legacy()
        for name in ("predictions_shard0_of_2.json", "predictions_shard1_of_2.json",
                     "predictions_shard0_of_1.json"):
            integrity.write_json([], self.root/name)
        with self.assertRaises(ValueError):
            integrity.shard_files(self.root, "predictions_shard")
        with self.assertWarns(UserWarning), self.assertRaises(ValueError):
            integrity.check_complete(self.root, {"benchmark": "refcoco"})

    def test_missing_manifest_is_not_legacy(self):
        integrity.begin_shard(self.args, self.config)
        (self.root / "run.json").unlink()
        with self.assertRaises(ValueError):
            integrity.check_complete(self.root, self.config)

    def test_manifest_version_and_extra_fields(self):
        integrity.begin_shard(self.args, self.config)
        manifest = self.root / "run.json"
        record = integrity.read_json(manifest)
        self.assertEqual(record.pop("format_version"), 1)
        (self.root / "config_used.yaml").unlink()
        self.args.resume = True
        for v in ({}, {"format_version": 1, "new_metadata": {"gpu": "mock"}}):
            integrity.write_json({**record, **v}, manifest)
            self.assertTrue(integrity.begin_shard(self.args, self.config))
            self.assertEqual(yaml.safe_load((self.root / "config_used.yaml").read_text()), self.config)
        integrity.write_json({**record, "format_version": 2}, manifest)
        with self.assertRaises(ValueError):
            integrity.begin_shard(self.args, self.config)

    def test_legacy_geneval_prompt_source(self):
        ref = self.base / "reference.jsonl"
        ref.write_text(json.dumps({"prompt": "example"})+"\n")
        self.assertEqual(load_prompts(self.root, ref), [{"prompt": "example"}])
        integrity.write_json({"shards": 1}, self.root / "run.json")
        with self.assertRaises(ValueError):
            load_prompts(self.root, ref)

    def test_legacy_score_cli(self):
        import contextlib
        import io
        import sys
        from unittest.mock import patch
        from evaluate import run
        from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG
        self.legacy()
        ids = [f"validation_{sub}_{i}" for sub in CAT_SHORT2LONG.values() for i in range(30)]
        answers = {k: {"ground_truth": "B", "question_type": "multiple-choice"} for k in ids}
        integrity.write_json(answers, self.args.data_root / "mmmu/answer_dict_val.json")
        for i in range(4):
            integrity.write_json(dict.fromkeys(ids[i::4], "B"), self.root / f"prediction_shard{i}_of_4.json")
        integrity.write_json({"archive": True}, self.root / "score.json")
        original = {p:p.read_bytes() for p in self.root.iterdir()}
        argv = ["run", "score", "--config", str(self.cfg), "--data_root", str(self.args.data_root),
                "--output_dir", str(self.root)]
        with patch.object(sys, "argv", argv), self.assertWarns(UserWarning), contextlib.redirect_stdout(io.StringIO()):
            run.main()
        self.assertEqual(integrity.read_json(self.root / "rescored/score.json")["num_questions"], 900)
        self.assertEqual(original, {p:p.read_bytes() for p in original})
        self.assertFalse((self.root / "run.json").exists())

    def test_replaced_annotations_at_same_path(self):
        path = self.args.data_root / "mmmu/answer_dict_val.json"
        integrity.write_json({"q": "A"}, path)
        with integrity.shard_writer(self.args, self.config):
            pass
        integrity.write_json({"q": "B"}, path)
        self.args.resume = True
        with self.assertRaises(ValueError):
            integrity.begin_shard(self.args, self.config)
        with self.assertRaises(ValueError):
            integrity.check_complete(self.root, self.config, self.args.data_root)

    def test_marker_for_another_shard(self):
        integrity.begin_shard(self.args, self.config)
        integrity.write_json({"shard": 7}, self.root / ".done-0")
        with self.assertRaises(ValueError):
            integrity.check_complete(self.root, self.config)

    def test_score_rejects_conflicting_saved_config(self):
        with integrity.shard_writer(self.args, self.config):
            pass
        (self.root / "config_used.yaml").write_text("benchmark: geneval\n")
        with self.assertRaises(ValueError):
            integrity.check_complete(self.root, self.config)

    def test_resume_without_version_or_reference_hash(self):
        integrity.begin_shard(self.args, self.config)
        path = self.root / "run.json"
        saved = integrity.read_json(path)
        saved.pop("format_version")
        saved.pop("reference_sha256", None)
        integrity.write_json(saved, path)
        self.args.resume = True
        self.assertTrue(integrity.begin_shard(self.args, self.config))
