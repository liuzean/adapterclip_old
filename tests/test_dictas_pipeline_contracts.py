"""CPU-only scheduler regressions. No DictAS model, data decoding or CUDA calls."""

from contextlib import redirect_stdout
import csv
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("dictas_pipeline", ROOT / "Reference/DictAS/run_train_test.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class PipelineContracts(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / "results/static_checks"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="dictas_", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.session = Path(self.temporary.name).resolve()
        self.state = dict(complete=False, current=None, phase="initializing", completed={}, attempts=[])
        self.config = dict(seed=222, epoch=30, batch_size=24, device_id=0,
                           pretrained_path="local_clip.pt")

    def completed_record(self, session, state, config, dataset, shot, checkpoint):
        output = session / pipeline.key(dataset, shot)
        output.mkdir(parents=True)
        pipeline.write_json(output / "experiment_config.json", {})
        names = ["experiment_config.json"]
        if shot is None:
            for name in ("best.pth", "epoch_30.pth"):
                (output / name).write_bytes(b"synthetic checkpoint; never loaded")
                names.append(name)
        else:
            self.assertEqual(checkpoint, session / "train/best.pth")
            name = f"results_{dataset}.csv"
            with (output / name).open("w", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=["objects", *pipeline.METRICS.values()])
                writer.writeheader()
                writer.writerow(dict(objects="mean", **{k: 50 for k in pipeline.METRICS.values()}))
            (output / "references.csv").write_text("synthetic references", encoding="utf-8")
            names += [name, "references.csv"]
        return dict(output=str(output), artifacts={name: pipeline.digest(output / name) for name in names})

    def test_order_and_checkpoint_arguments(self):
        jobs = pipeline.jobs()
        self.assertEqual(len(jobs), 19)
        self.assertEqual(jobs[:4], [("visa", None), ("mvtec", 1), ("mvtec", 2), ("mvtec", 4)])
        self.assertEqual(jobs[4:], [(ds, shot) for ds in pipeline.DATASETS[1:] for shot in (1, 2, 4)])
        checkpoint = self.session / "train/best.pth"
        args = pipeline.command(self.config, "BTAD", 2, self.session / "output", checkpoint)
        self.assertEqual(args[args.index("--checkpoint_path") + 1], str(checkpoint))
        self.assertEqual(args[args.index("--k_shot") + 1], "2")
        self.assertEqual(args[args.index("--seed") + 1], "222")

    def test_wrong_parent_environment_does_not_select_worker_python(self):
        with patch.object(pipeline.sys, "executable", "E:/wrong/Adaptclip/python.exe"):
            for dataset, shot in pipeline.jobs():
                args = pipeline.command(self.config, dataset, shot, self.session / "output", self.session / "best.pth")
                self.assertEqual(args[0], str(pipeline.DEFAULT_PYTHON))

    def test_explicit_worker_python_is_used(self):
        self.config["python_executable"] = "E:/custom/DictAS/python.exe"
        args = pipeline.command(self.config, "mvtec", 1, self.session / "output", self.session / "best.pth")
        self.assertEqual(args[0], self.config["python_executable"])

    def test_test_only_uses_partial_train_best_and_runs_all_tests(self):
        output = self.session / "train"
        output.mkdir()
        (output / "best.pth").write_bytes(b"synthetic selected checkpoint")
        pipeline.write_json(output / "experiment_config.json", dict(dataset="visa", seed=222))
        self.state["attempts"].append(dict(key="train", output=str(output)))
        with redirect_stdout(io.StringIO()):
            pipeline.select_existing_best(self.session, self.state, self.config)
        self.assertFalse(self.state["completed"]["train"]["training_complete"])
        self.assertTrue(self.config["training_stopped_early"])
        self.assertFalse((output / "epoch_30.pth").exists())
        with patch.object(pipeline, "run_job", side_effect=self.completed_record) as run, redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, self.state, self.config)
        self.assertEqual(run.call_count, 18)
        self.assertEqual(run.call_args_list[0].args[3:5], ("mvtec", 1))
        self.assertTrue(self.state["complete"])

    def test_test_only_requires_existing_best(self):
        output = self.session / "train"
        output.mkdir()
        pipeline.write_json(output / "experiment_config.json", dict(dataset="visa", seed=222))
        self.state["attempts"].append(dict(key="train", output=str(output)))
        with self.assertRaises(FileNotFoundError):
            pipeline.select_existing_best(self.session, self.state, self.config)
        self.assertNotIn("train", self.state["completed"])

    def test_failure_stops_then_resume_skips_completed_stages(self):
        seen = []

        def failing_job(*args):
            dataset, shot = args[3:5]
            seen.append((dataset, shot))
            if (dataset, shot) == ("mvtec", 2):
                raise RuntimeError("synthetic test failure")
            return self.completed_record(*args)

        with patch.object(pipeline, "run_job", side_effect=failing_job), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic test failure"):
                pipeline.execute(self.session, self.state, self.config)
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["current"], dict(dataset="mvtec", shot=2))
        self.assertEqual(saved["phase"], "stopped")
        self.assertEqual(seen, [("visa", None), ("mvtec", 1), ("mvtec", 2)])

        with patch.object(pipeline, "run_job", side_effect=self.completed_record) as run, redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, saved, self.config)
        self.assertEqual(run.call_args_list[0].args[3:5], ("mvtec", 2))
        self.assertEqual(run.call_count, 17)
        self.assertTrue(saved["complete"])
        with (self.session / "metrics_summary.csv").open(encoding="utf-8-sig") as stream:
            self.assertEqual(len(list(csv.DictReader(stream))), 18)

    def test_interrupt_is_recorded(self):
        def interrupted_job(*args):
            if args[4] is None:
                return self.completed_record(*args)
            raise KeyboardInterrupt

        with patch.object(pipeline, "run_job", side_effect=interrupted_job), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.execute(self.session, self.state, self.config)
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["phase"], "stopped")
        self.assertEqual(saved["error"], "KeyboardInterrupt")
        self.assertEqual(saved["current"], dict(dataset="mvtec", shot=1))

    def test_changed_checkpoint_stops_resume(self):
        record = self.completed_record(self.session, self.state, self.config, "visa", None, None)
        self.state["completed"]["train"] = record
        (self.session / "train/best.pth").write_bytes(b"changed checkpoint")
        with patch.object(pipeline, "run_job") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Completed output changed"):
                pipeline.execute(self.session, self.state, self.config)
        run.assert_not_called()

    def test_failed_child_is_waited_and_cleanup_runs(self):
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout = io.StringIO("synthetic worker failure\n")
        child.wait.return_value = 1
        child.poll.return_value = 1
        with patch.object(pipeline.subprocess, "Popen", return_value=child), patch.object(pipeline, "cleanup") as cleanup:
            with redirect_stdout(io.StringIO()), self.assertRaisesRegex(RuntimeError, "subsequent jobs stopped"):
                pipeline.run_job(self.session, self.state, self.config, "mvtec", 2, self.session / "best.pth")
        child.wait.assert_called_once()
        cleanup.assert_called_once()
        self.assertTrue(child.stdout.closed)


if __name__ == "__main__":
    unittest.main()
