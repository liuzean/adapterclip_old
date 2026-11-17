"""CPU-only regressions for floating-point bounds and designated resume.

All campaigns and artifacts are synthetic temporary files. No model is loaded,
and CLI tests replace execution with mocks or use the read-only dry run.
"""

from contextlib import nullcontext, redirect_stderr, redirect_stdout
import importlib.util
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dictas_recovery_pipeline", ROOT / "Reference/DictAS/run_official_comparison.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class RecoveryContracts(unittest.TestCase):
    def setUp(self):
        checks = ROOT / "results/static_checks"
        checks.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="dictas_recovery_", dir=checks)
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.campaigns = self.root / "campaigns"
        self.campaigns.mkdir()

    def campaign(self, name="official_K_seed10", *, marked=True, complete=False, completed=30):
        session = self.campaigns / name
        session.mkdir()
        plan = pipeline.jobs("all")
        config = dict(jobs=plan, weights={}, references={}, locked_files=[],
                      shared_modes=True, verification_cache=str(self.root / "verification"),
                      python_executable=str(Path(sys.executable).resolve()), device_id=0,
                      pretrained_path="unused_local_clip.pt", resume_by_default=marked)
        records = {}
        for job in plan[:completed]:
            output = session / "synthetic" / job["dataset"] / str(job["shot"]) / job["variant"]
            output.mkdir(parents=True)
            artifact = output / "completed.txt"
            artifact.write_text(pipeline.key(job), encoding="utf-8")
            records[pipeline.key(job)] = dict(job, output=str(output),
                                              artifacts={artifact.name: pipeline.digest(artifact)})
        state = dict(complete=complete, phase="completed" if complete else "ready_to_resume",
                     current=None if complete else plan[completed],
                     completed=records, attempts=[], error=None,
                     physical_step=16, physical_total=75)
        pipeline.write_json(session / "campaign_config.json", config)
        pipeline.write_json(session / "run_status.json", state)
        return session, config, state

    def metric_csv(self, name, value, *, native=False):
        path = self.root / name
        names = {"I-AUROC": "auroc_sp", "I-AP": "ap_sp", "I-F1max": "f1_sp",
                 "P-AUROC": "auroc_px", "P-AP": "ap_px", "P-F1max": "f1_px"}
        if native:
            row = dict(objects="mean", **{source: 50 for source in names.values()})
            row["ap_sp"] = value
            pipeline.write_csv(path, ["objects", *names.values()], [row])
        else:
            row = dict(Category="Mean", **{metric: 50 for metric in pipeline.METRICS})
            row["I-AP"] = value
            pipeline.write_csv(path, ["Category", *pipeline.METRICS], [row])
        return path

    def test_percentage_bounds_allow_only_tiny_finite_boundary_roundoff(self):
        for value in (0, 50, 100, "100.00000000000003", -1e-13):
            with self.subTest(value=value):
                self.assertTrue(pipeline.valid_percentage(value))
        for value in (-.01, 100.01, float("nan"), float("inf"), float("-inf"), None, "invalid"):
            with self.subTest(value=value):
                self.assertFalse(pipeline.valid_percentage(value))

    def test_native_metric_reader_preserves_roundoff_instead_of_clipping(self):
        value = 100.00000000000003
        path = self.metric_csv("native.csv", value, native=True)
        original = path.read_bytes()
        rows = pipeline.metric_rows(path, "mvtec", 1)
        self.assertEqual(rows[0]["I-AP"], value)
        self.assertGreater(rows[0]["I-AP"], 100)
        self.assertEqual(path.read_bytes(), original)
        self.metric_csv("native.csv", 100.01, native=True)
        with self.assertRaisesRegex(ValueError, "Invalid metrics"):
            pipeline.metric_rows(path, "mvtec", 1)

    def test_common_metric_validator_accepts_boundary_roundoff_without_rewriting(self):
        job = dict(dataset="mvtec", shot=1, variant="DictAS_official222_seg", role="official_retest")
        path = self.metric_csv("common_metrics.csv", 100.00000000000003)
        original = path.read_bytes()
        pipeline.validate_output(self.root, dict(completed={}), {}, job, self.root)
        self.assertEqual(path.read_bytes(), original)
        for invalid in (100.01, float("nan"), float("inf")):
            self.metric_csv("common_metrics.csv", invalid)
            with self.subTest(value=invalid), self.assertRaisesRegex(ValueError, "Invalid six-metric row"):
                pipeline.validate_output(self.root, dict(completed={}), {}, job, self.root)

    def test_default_resume_selects_only_designated_unfinished_session(self):
        self.campaign("unmarked", marked=False, completed=0)
        self.campaign("already_complete", complete=True, completed=0)
        session, _, _ = self.campaign()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns):
            self.assertEqual(pipeline.default_resume_session(), session)

    def test_default_resume_ignores_complete_and_unmarked_campaigns(self):
        self.campaign("unmarked", marked=False, completed=0)
        self.campaign("complete", complete=True, completed=0)
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns):
            self.assertIsNone(pipeline.default_resume_session())

    def test_multiple_designated_sessions_require_explicit_selection(self):
        self.campaign("one", completed=0)
        self.campaign("two", completed=0)
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             self.assertRaisesRegex(ValueError, "Multiple designated"):
            pipeline.default_resume_session()

    def test_no_arguments_resume_existing_campaign_without_allocating_new_outputs(self):
        session, _, state = self.campaign()
        original_state = (session / "run_status.json").read_bytes()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "session_lock", side_effect=lambda path: nullcontext()), \
             patch.object(pipeline, "resolve_python", return_value="verified_python.exe"), \
             patch.object(pipeline, "execute") as execute, \
             patch.object(pipeline, "preflight") as preflight, \
             patch.object(pipeline, "reserve_output") as reserve, \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(io.StringIO()):
            pipeline.main([])
        execute.assert_called_once()
        self.assertEqual(execute.call_args.args[0], session)
        self.assertEqual(execute.call_args.args[1]["completed"], state["completed"])
        self.assertEqual(execute.call_args.args[1]["current"]["dataset"], "mvtec")
        self.assertEqual(execute.call_args.args[1]["current"]["shot"], 1)
        preflight.assert_not_called()
        reserve.assert_not_called()
        child.assert_not_called()
        self.assertEqual((session / "run_status.json").read_bytes(), original_state)

    def test_default_dry_run_checks_completed_artifacts_and_reports_mvtec_one_shot(self):
        session, _, state = self.campaign()
        before = {name: (session / name).read_bytes()
                  for name in ("run_status.json", "campaign_config.json")}
        printed = io.StringIO()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "execute") as execute, \
             patch.object(pipeline, "session_lock") as lock, \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(printed):
            pipeline.main(["--dry_run"])
        self.assertIn("下一轮：mvtec，1-shot", printed.getvalue())
        self.assertIn("30/132", printed.getvalue())
        self.assertIn("未启动模型或子进程", printed.getvalue())
        execute.assert_not_called()
        lock.assert_not_called()
        child.assert_not_called()
        for name, content in before.items():
            self.assertEqual((session / name).read_bytes(), content)
        self.assertEqual(len(state["completed"]), 30)

    def test_explicit_resume_dry_run_does_not_require_default_marker(self):
        session, _, _ = self.campaign(marked=False)
        printed = io.StringIO()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "execute") as execute, \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(printed):
            pipeline.main(["--resume_from", str(session), "--dry_run"])
        self.assertIn("下一轮：mvtec，1-shot", printed.getvalue())
        execute.assert_not_called()
        child.assert_not_called()

    def test_status_remains_read_only_and_never_starts_or_validates_a_model(self):
        session, _, _ = self.campaign()
        before = (session / "run_status.json").read_bytes()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "verify_inputs") as verify_inputs, \
             patch.object(pipeline, "execute") as execute, \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(io.StringIO()):
            pipeline.main(["--status", str(session)])
        verify_inputs.assert_not_called()
        execute.assert_not_called()
        child.assert_not_called()
        self.assertEqual((session / "run_status.json").read_bytes(), before)

    def test_resume_dry_run_rejects_changed_completed_artifact_before_worker(self):
        session, _, state = self.campaign()
        first = next(iter(state["completed"].values()))
        (Path(first["output"]) / "completed.txt").write_text("changed", encoding="utf-8")
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Completed output changed"):
                pipeline.main(["--dry_run"])
        child.assert_not_called()

    def test_resume_dry_run_rejects_changed_locked_input(self):
        session, config, _ = self.campaign()
        weight = self.root / "published.pth"
        weight.write_bytes(b"synthetic weights; never loaded")
        config["weights"] = dict(visa=dict(path=str(weight), sha256=pipeline.digest(weight)))
        pipeline.write_json(session / "campaign_config.json", config)
        weight.write_bytes(b"changed input")
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Locked input changed"):
                pipeline.main(["--dry_run"])
        child.assert_not_called()

    def test_new_run_explicitly_bypasses_designated_campaign(self):
        session, _, _ = self.campaign()
        original = (session / "run_status.json").read_bytes()
        fresh = self.campaigns / "fresh"
        fresh.mkdir()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "default_resume_session") as selection, \
             patch.object(pipeline, "preflight", side_effect=lambda config: config), \
             patch.object(pipeline, "reserve_output", return_value=fresh), \
             patch.object(pipeline, "make_reference_ledgers", return_value={}), \
             patch.object(pipeline, "session_lock", side_effect=lambda path: nullcontext()), \
             patch.object(pipeline, "resolve_python", return_value="verified_python.exe"), \
             patch.object(pipeline, "execute") as execute, \
             patch.object(pipeline.subprocess, "Popen") as child, redirect_stdout(io.StringIO()):
            pipeline.main(["--new_run"])
        selection.assert_not_called()
        self.assertEqual(execute.call_args.args[0], fresh)
        self.assertEqual(execute.call_args.args[1]["completed"], {})
        self.assertEqual((session / "run_status.json").read_bytes(), original)
        child.assert_not_called()

    def test_saved_settings_are_not_silently_overridden_on_automatic_resume(self):
        self.campaign()
        with patch.object(pipeline, "RESULT_ROOT", self.campaigns), \
             patch.object(pipeline, "execute") as execute, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as error:
                pipeline.main(["--scope", "common"])
        self.assertEqual(error.exception.code, 2)
        execute.assert_not_called()


if __name__ == "__main__":
    unittest.main()
