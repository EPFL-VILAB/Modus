"""Input and provenance checks with small local fixtures."""
import io
import json
from pathlib import Path
import tarfile
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from PIL import Image

from evaluate import preflight
from evaluate.benchmarks import dense
from evaluate.common import write_json
from evaluate.geneval_scorer.validate import TASK_COUNTS, load_prompts


class PreflightTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_geneval_metadata_and_detector(self):
        folder = self.root / "geneval"
        (folder / "detector").mkdir(parents=True)
        path = folder / "evaluation_metadata_long.jsonl"
        rows = [dict(tag=tag, prompt=f"{tag} {i}", include=[{"class": "test", "count": 1}])
                for tag, count in TASK_COUNTS.items() for i in range(count)]
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        with self.assertRaises(FileNotFoundError):
            preflight.check_geneval(self.root)
        (folder / "detector/mask2former_swin-s-p4-w7-224_lsj_8x2_50e_coco.pth").write_bytes(b"x")
        self.assertIn("553", preflight.check_geneval(self.root))
        for modified in (rows[:-1] + [rows[-7]], rows[:-1] + [dict(rows[-1], tag="position")]):
            path.write_text("".join(json.dumps(row) + "\n" for row in modified))
            with self.assertRaises(ValueError):
                preflight.check_geneval(self.root)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        write_json(rows, self.root / "prompts.json")
        self.assertEqual(load_prompts(self.root, path), rows)
        write_json(rows[::-1], self.root / "prompts.json")
        with self.assertRaisesRegex(ValueError, "differ"):
            load_prompts(self.root, path)
        path.write_text("")
        with self.assertRaises(ValueError):
            preflight.check_geneval(self.root)

    def test_refcoco_inconsistent_dimensions(self):
        row = dict(image="image.jpg", width=4, height=5)
        with patch.object(preflight.refcoco, "load_rows", return_value=[row, dict(row, width=3)]):
            with self.assertRaisesRegex(ValueError, "Conflicting dimensions"):
                preflight.check_refcoco(self.root)

    def test_diode_archive_members(self):
        mg = self.root / "Marigold"
        spec = dense.DATASETS["diode"]
        for key in ("config", "script", "split"):
            f = mg / spec[key]
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text("a.png d.npy mask.npy\n")
        path = self.root / spec["images"] / "a.png"
        path.parent.mkdir()
        Image.new("RGB", (4, 4)).save(path)
        archive = self.root / spec["base"] / "diode/diode_val.tar"
        archive.parent.mkdir(parents=True)
        with patch.object(dense, "split_files", return_value=[(Path("a.png"), None)]):
            for paths in (["a.png", "d.npy"], ["a.png", "d.npy", "mask.npy"]):
                with tarfile.open(archive, "w") as tar:
                    for name in paths:
                        info = tarfile.TarInfo("./" + name)
                        info.size = 1
                        tar.addfile(info, io.BytesIO(b"x"))
                if len(paths) == 2:
                    with self.assertRaisesRegex(ValueError, "mask.npy"):
                        preflight.check_dense(self.root, mg, "diode")
                else:
                    self.assertIn("1 input", preflight.check_dense(self.root, mg, "diode"))

    def test_split_rejects_escape(self):
        path = self.root / dense.DATASETS["diode"]["split"]
        path.parent.mkdir(parents=True)
        path.write_text("../other.png d.npy mask.npy")
        with self.assertRaisesRegex(ValueError, "Unexpected split path"):
            dense.split_files({"dataset": "diode", "target": "depth"},
                              SimpleNamespace(marigold_dir=self.root, output_dir=self.root))
