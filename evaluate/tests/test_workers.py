"""Exercise worker ownership, abrupt failure and the real launcher without CUDA."""
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest

from evaluate.integrity import read_json, shard_writer, write_json
from evaluate.mmmu_scorer.data_utils import CAT_SHORT2LONG


class WorkerTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="eval workers ")
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.out = self.base / "predictions"
        self.out.mkdir()
        self.model = self.base / "model"
        self.model.mkdir()
        (self.model / "weights").write_text("fixture")
        self.config = "evaluate/configs/mmmu.yaml"

    def test_concurrent_resume_and_exception_cleanup(self):
        args = SimpleNamespace(output_dir=self.out, data_root=self.base,
                               checkpoint=self.model, modality_config=self.config,
                               shard=(0, 1), resume=True, limit=0)
        with self.assertRaises(InterruptedError):
            with shard_writer(args, {}) as active:
                self.assertTrue(active)
                with self.assertRaisesRegex(ValueError, "still running"):
                    with shard_writer(args, {}):
                        self.fail("two writers for one shard")
                raise InterruptedError()
        self.assertFalse((self.out / ".done-0").exists())
        with shard_writer(args, {}) as active:
            self.assertTrue(active)
        with shard_writer(args, {}) as active:
            self.assertFalse(active)

    def test_launcher_restart(self):
        n = 3
        ids = [f"validation_{s}_{i}" for s in CAT_SHORT2LONG.values() for i in range(30)]
        answers = {k: {"ground_truth": "A", "question_type": "multiple-choice"} for k in ids}
        write_json(answers, self.base / "mmmu/answer_dict_val.json")
        # Only replace model loading, dataset loading and inference in the worker.
        worker = self.base / "worker.py"
        worker.write_text("""
import os, sys
from pathlib import Path
from evaluate import run
from evaluate.benchmarks import mmmu
from evaluate.integrity import read_json

def load(*args):
    if os.environ['CUDA_VISIBLE_DEVICES'] == os.environ['STOP_DEVICE']:
        os._exit(17)

run.load_inferencer = load
mmmu.seed_all = lambda seed: None
mmmu.load_data = lambda root: list(read_json(Path(root)/'mmmu/answer_dict_val.json'))
mmmu.build_item = lambda key, cfg: (key, 'question', [], {'A':'yes'})
mmmu.call = lambda *a, **kw: {'text':'A'}
run.main()
""")
        wrapper = self.base / "python"
        wrapper.write_text("""#!/bin/bash
if [[ "$3" == "generate" ]]; then
    shift 2
    exec "$PYEXE" "$WORKER" "$@"
fi
exec "$PYEXE" "$@"
""")
        wrapper.chmod(0o755)
        env = dict(os.environ, PYEXE=sys.executable, WORKER=str(worker), NUM_GPUS=str(n),
                   CUDA_VISIBLE_DEVICES=",".join(str(2*i+1) for i in range(n)),
                   PYTHONPATH=str(Path.cwd()) + os.pathsep + os.environ.get("PYTHONPATH", ""),
                   PATH=str(self.base) + os.pathsep + os.environ["PATH"])
        cmd = ["bash", "evaluate/scripts/run_benchmark.sh", self.config, str(self.base),
               str(self.out), "--checkpoint", str(self.model), "--modality_config", self.config]
        def launch(*extra, stop=""):
            return subprocess.run(cmd + list(extra), env=dict(env, STOP_DEVICE=stop),
                                  capture_output=True, text=True, timeout=120)

        failed = launch(stop="3")
        self.assertNotEqual(failed.returncode, 0)
        self.assertIn("Shard 1 failed", failed.stderr)
        self.assertFalse((self.out / "score.json").exists())
        self.assertFalse((self.out / ".done-1").exists())
        saved = {p: p.stat().st_mtime_ns for p in self.out.glob("prediction_shard*.json")}
        self.assertEqual(len(saved), n-1)
        resumed = launch("--resume")
        self.assertEqual(resumed.returncode, 0, resumed.stderr)
        self.assertTrue(all(p.stat().st_mtime_ns == t for p, t in saved.items()))
        score = read_json(self.out / "score.json")
        self.assertEqual((score["num_questions"], score["accuracy"]), (900, 100.0))

    def test_launcher_forwards_termination(self):
        import time
        wrapper = self.base / "python"
        wrapper.write_text("""#!/bin/bash
trap 'touch "$TRACE/stopped-$CUDA_VISIBLE_DEVICES"; exit 0' TERM
touch "$TRACE/ready-$CUDA_VISIBLE_DEVICES"
for ((i=0;i<60;i++)); do sleep 0.1; done
""")
        wrapper.chmod(0o755)
        env = dict(os.environ, TRACE=str(self.base), CUDA_VISIBLE_DEVICES="3,7", NUM_GPUS="2",
                   PATH=str(self.base) + os.pathsep + os.environ["PATH"])
        cmd = ["bash", "evaluate/scripts/run_benchmark.sh", self.config, str(self.base), str(self.out)]
        with subprocess.Popen(cmd, env=env) as launcher:
            try:
                deadline = time.monotonic() + 4
                while len(list(self.base.glob("ready-*"))) < 2 and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertEqual(len(list(self.base.glob("ready-*"))), 2)
            finally:
                launcher.terminate()
            self.assertEqual(launcher.wait(timeout=8), 143)
        self.assertEqual(len(list(self.base.glob("stopped-*"))), 2)
