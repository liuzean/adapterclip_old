"""CPU-only published-weight scheduler contracts; no model/CUDA inference."""

from contextlib import redirect_stdout
import csv
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dictas_official_pipeline", ROOT / "Reference/DictAS/run_official_comparison.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class OfficialComparisonContracts(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / "results/static_checks"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="dictas_official_", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.session = Path(self.temporary.name).resolve()
        self.plan = [dict(dataset="BTAD", shot=1, variant=variant, role="common_six")
                     for variant in pipeline.VARIANTS[:3]]
        self.state = dict(complete=False, phase="initializing", current=None,
                          completed={}, attempts=[], error=None)
        self.config = dict(jobs=self.plan, weights={}, references={}, device_id=0,
                           python_executable="E:/DictAS/python.exe", pretrained_path="clip.pt")

    def fake_completed(self, session, state, config, job):
        output = session / job["variant"] / job["dataset"] / str(job["shot"])
        output.mkdir(parents=True, exist_ok=False)
        metric = 60 if job["variant"] == "K" else 65
        pipeline.write_csv(output / "common_metrics.csv", ["Category", *pipeline.METRICS], [
            dict(Category="01", **{name: metric for name in pipeline.METRICS}),
            dict(Category="Mean", **{name: metric for name in pipeline.METRICS})])
        pipeline.write_csv(output / "common_image_scores.csv",
                           ["Category", "Image Path", "Label", "Image Score"], [
                               {"Category": "01", "Image Path": str(session / "query.png"),
                                "Label": 1, "Image Score": .75}])
        pipeline.write_csv(output / "references.csv", ["Category", "Image Path"], [
            {"Category": "01", "Image Path": str(session / "normal.png")}])
        native_name = f"results_{'visa' if job['dataset'] == 'Visa' else job['dataset']}.csv"
        native_keys = ("auroc_sp", "ap_sp", "f1_sp", "auroc_px", "ap_px", "f1_px")
        pipeline.write_csv(output / native_name, ["objects", *native_keys], [
            dict(objects="01", **{name: metric for name in native_keys}),
            dict(objects="mean", **{name: metric for name in native_keys})])
        names = ("common_metrics.csv", "common_image_scores.csv", "references.csv", native_name)
        return dict(job, output=str(output),
                    artifacts={name: pipeline.digest(output / name) for name in names})

    def configure_command(self):
        self.config["weights"] = {
            source: dict(path=f"official/train_{source}.pth", sha256="unused-by-command")
            for source in ("visa", "mvtec")}
        self.config["references"] = {
            f"{dataset}_{shot}shot": dict(path=f"ledgers/{dataset}_{shot}.csv")
            for dataset in pipeline.DATASETS for shot in pipeline.SHOTS}

    @staticmethod
    def argument(command, name):
        return command[command.index(name) + 1]

    def test_job_scopes_never_train_and_finish_all_official_tests_first(self):
        expected_counts = {"all": 132, "common": 90, "official": 42}
        for scope, count in expected_counts.items():
            with self.subTest(scope=scope):
                jobs = pipeline.jobs(scope)
                self.assertEqual(len(jobs), count)
                self.assertEqual(len({pipeline.key(job) for job in jobs}), count)
                self.assertTrue(all(job["shot"] in (1, 2, 4) for job in jobs))
                if scope != "common":
                    self.assertEqual([(job["dataset"], job["shot"], job["variant"], job["role"])
                                      for job in jobs[:42]],
                                     [(dataset, shot, variant, "official_retest")
                                      for dataset in ("BTAD", "MPDD", "SDD", "DTD", "part_glass", "mvtec", "Visa")
                                      for shot in (1, 2, 4) for variant in pipeline.OFFICIAL_VARIANTS])
                    self.assertTrue(all(job["role"] == "common_six" for job in jobs[42:]))
                else:
                    self.assertTrue(all(job["dataset"] != "mvtec" for job in jobs))

    def test_common_schedule_finishes_all_shots_before_next_dataset(self):
        jobs = pipeline.jobs("common")
        for index, dataset in enumerate(pipeline.DATASETS):
            group = jobs[index * 15:(index + 1) * 15]
            self.assertEqual([(job["dataset"], job["shot"], job["variant"]) for job in group],
                             [(dataset, shot, variant) for shot in (1, 2, 4)
                              for variant in pipeline.VARIANTS])

    def test_commands_pin_worker_and_official_source_weights(self):
        self.configure_command()
        for job in pipeline.jobs("all"):
            with self.subTest(job=job):
                args = pipeline.command(self.config, job, self.session / "new_output")
                self.assertEqual(args[0], self.config["python_executable"])
                self.assertNotEqual(Path(args[2]).name, "train.py")
                if job["variant"] == "K":
                    self.assertEqual(Path(args[2]).name, "evaluate_k_common.py")
                    self.assertEqual(self.argument(args, "--seed"), "10")
                    self.assertEqual(self.argument(args, "--evaluation_size"), "518")
                else:
                    self.assertEqual(Path(args[2]).name, "test.py")
                    source = "mvtec" if job["dataset"] == "Visa" else "visa"
                    self.assertEqual(self.argument(args, "--checkpoint_path"), f"official/train_{source}.pth")
                    self.assertEqual(self.argument(args, "--image_size"), "336")
                    self.assertEqual(self.argument(args, "--common_evaluation_size"), "518")

    def test_shared_seed10_seed222_and_official_refs_are_explicit(self):
        self.configure_command()
        for variant in (*pipeline.VARIANTS[1:], *pipeline.OFFICIAL_VARIANTS):
            job = dict(dataset="BTAD", shot=2, variant=variant)
            args = pipeline.command(self.config, job, self.session / variant)
            shared = variant.startswith("DictAS_Kref")
            self.assertEqual(self.argument(args, "--seed"), "222" if "222" in variant else "10")
            self.assertEqual("--reference_csv" in args, shared)
            if shared:
                self.assertEqual(self.argument(args, "--reference_csv"), "ledgers/BTAD_2.csv")
            self.assertNotIn("--random_references", args)
            self.assertEqual(self.argument(args, "--TEST_For_BESTSEGMENTATION"),
                             "True" if variant.endswith("_seg") else "False")

    def test_seed222_common_control_keeps_exact_seed10_k_reference_csv(self):
        self.configure_command()
        for mode in ("seg", "cls"):
            seed10 = dict(dataset="MPDD", shot=4, variant=f"DictAS_Kref_{mode}")
            seed222 = dict(seed10, variant=f"DictAS_Kref222_{mode}")
            first = pipeline.command(self.config, seed10, self.session / "first")
            second = pipeline.command(self.config, seed222, self.session / "second")
            self.assertEqual(self.argument(first, "--reference_csv"), "ledgers/MPDD_4.csv")
            self.assertEqual(self.argument(second, "--reference_csv"), self.argument(first, "--reference_csv"))
            self.assertEqual(self.argument(first, "--seed"), "10")
            self.assertEqual(self.argument(second, "--seed"), "222")
            for name in ("--checkpoint_path", "--image_size", "--TEST_For_BESTSEGMENTATION",
                         "--features_list", "--data_protocol", "--common_evaluation_size"):
                self.assertEqual(self.argument(first, name), self.argument(second, name))

    def test_failure_records_exact_condition_then_resume_skips_completed(self):
        seen = []

        def failing(session, state, config, job):
            seen.append(pipeline.key(job))
            if job == self.plan[1]:
                raise RuntimeError("synthetic worker failure")
            return self.fake_completed(session, state, config, job)

        with patch.object(pipeline, "run_job", side_effect=failing), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "synthetic worker failure"):
                pipeline.execute(self.session, self.state, self.config)
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["phase"], "stopped")
        self.assertFalse(saved["complete"])
        self.assertEqual(saved["current"], self.plan[1])
        self.assertEqual(seen, [pipeline.key(job) for job in self.plan[:2]])
        self.assertEqual(list(saved["completed"]), [pipeline.key(self.plan[0])])
        with patch.object(pipeline, "run_job", side_effect=self.fake_completed) as run, redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, saved, self.config)
        self.assertEqual([call.args[3] for call in run.call_args_list], self.plan[1:])
        self.assertTrue(saved["complete"])
        self.assertIsNone(saved["current"])
        summary = pipeline.read_csv(self.session / "common_metrics_summary.csv")
        self.assertEqual(len(summary), 6)
        deltas = pipeline.read_csv(self.session / "deltas_vs_K.csv")
        self.assertEqual(len(deltas), 4)
        self.assertTrue(all(float(row[name]) == 5 for row in deltas for name in pipeline.METRICS))

    def test_keyboard_interrupt_records_variant_dataset_and_shot(self):
        with patch.object(pipeline, "run_job", side_effect=KeyboardInterrupt), redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.execute(self.session, self.state, self.config)
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["current"], self.plan[0])
        self.assertEqual(saved["error"], "KeyboardInterrupt")
        self.assertEqual(saved["phase"], "stopped")
        self.assertEqual(saved["completed"], {})

    def test_failure_near_official_end_blocks_common_stage_until_resume_finishes_it(self):
        self.config["jobs"] = pipeline.jobs("all")
        fail_at = self.config["jobs"][40]
        seen = []

        def fail_before_last_official(session, state, config, job):
            seen.append(job)
            if job == fail_at:
                raise RuntimeError("synthetic late official failure")
            return self.fake_completed(session, state, config, job)

        with patch.object(pipeline, "run_job", side_effect=fail_before_last_official), \
                patch.object(pipeline, "summarize"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "late official failure"):
                pipeline.execute(self.session, self.state, self.config)
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["current"], fail_at)
        self.assertEqual(len(saved["completed"]), 40)
        self.assertTrue(all(job["role"] == "official_retest" for job in seen))
        self.assertFalse(any(job["variant"] == "K" for job in seen))
        with patch.object(pipeline, "run_job", side_effect=self.fake_completed) as run, \
                patch.object(pipeline, "summarize"), redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, saved, self.config)
        resumed = [call.args[3] for call in run.call_args_list]
        self.assertEqual(resumed, self.config["jobs"][40:])
        self.assertEqual([job["role"] for job in resumed[:3]],
                         ["official_retest", "official_retest", "common_six"])
        self.assertEqual(resumed[2]["variant"], "K")
        self.assertTrue(saved["complete"])
        self.assertEqual(len(saved["completed"]), 132)

    def test_official_native_summary_stays_separate_from_common_comparison(self):
        official = dict(dataset="BTAD", shot=1, variant=pipeline.OFFICIAL_VARIANTS[0], role="official_retest")
        common = self.plan[0]
        self.config["jobs"] = [official, common]
        for job in self.config["jobs"]:
            self.state["completed"][pipeline.key(job)] = self.fake_completed(
                self.session, self.state, self.config, job)
        pipeline.summarize(self.session, self.state, self.config)
        native = pipeline.read_csv(self.session / "official_metrics_summary.csv")
        shared = pipeline.read_csv(self.session / "common_metrics_summary.csv")
        self.assertEqual(len(native), 2)
        self.assertEqual(len(shared), 2)
        self.assertTrue(all(row["Role"] == "official_retest" and row["EvaluationSize"] == "336" for row in native))
        self.assertTrue(all(row["Role"] == "common_six" and row["Variant"] == "K" for row in shared))
        self.assertEqual(pipeline.read_csv(self.session / "deltas_vs_K.csv"), [])

    def test_changed_official_weight_blocks_all_workers(self):
        weight = self.session / "published.pth"
        weight.write_bytes(b"synthetic published checkpoint; not loaded")
        self.config["weights"] = {"visa": dict(path=str(weight), sha256=pipeline.digest(weight))}
        weight.write_bytes(b"changed contents")
        with patch.object(pipeline, "run_job") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Locked input changed"):
                pipeline.execute(self.session, self.state, self.config)
        run.assert_not_called()
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["phase"], "stopped")
        self.assertIn("published.pth", saved["error"])

    def test_changed_completed_artifact_blocks_resume(self):
        record = self.fake_completed(self.session, self.state, self.config, self.plan[0])
        self.state["completed"][pipeline.key(self.plan[0])] = record
        (Path(record["output"]) / "common_metrics.csv").write_text("corrupted", encoding="utf-8")
        with patch.object(pipeline, "run_job") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Completed output changed"):
                pipeline.execute(self.session, self.state, self.config)
        run.assert_not_called()

    def test_changed_historical_k_reference_fingerprint_blocks_resume(self):
        history = self.session / "historical_K_refs.csv"
        locked = self.session / "locked_K_refs.csv"
        for path in (history, locked):
            path.write_text("Category,Image Path\n01,normal.png\n", encoding="utf-8")
        self.config["references"]["BTAD_1shot"] = dict(
            path=str(locked), sha256=pipeline.digest(locked),
            source=str(history), source_sha256=pipeline.digest(history))
        history.write_text("Category,Image Path\n01,replaced.png\n", encoding="utf-8")
        with patch.object(pipeline, "run_job") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Historical K reference ledger changed"):
                pipeline.execute(self.session, self.state, self.config)
        run.assert_not_called()

    def test_summary_labels_seed222_control_with_k_reference_provenance(self):
        self.config["jobs"] = [dict(dataset="BTAD", shot=1, variant=variant, role="common_six")
                               for variant in pipeline.VARIANTS]
        with patch.object(pipeline, "run_job", side_effect=self.fake_completed), redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, self.state, self.config)
        rows = pipeline.read_csv(self.session / "common_metrics_summary.csv")
        controls = [row for row in rows if row["Variant"].startswith("DictAS_Kref222")]
        self.assertEqual(len(controls), 4)
        self.assertTrue(all(row["Seed"] == "222" for row in controls))
        self.assertTrue(all(row["ReferenceProtocol"] == "K_fixed_seed10" for row in controls))

    def test_failed_child_is_waited_and_cleanup_runs(self):
        self.configure_command()
        job = self.plan[1]
        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout = io.StringIO("synthetic native evaluator error\n")
        child.wait.return_value = 1
        child.poll.return_value = 1
        with patch.object(pipeline.subprocess, "Popen", return_value=child), \
                patch.object(pipeline, "cleanup") as cleanup, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "remaining tests stopped"):
                pipeline.run_job(self.session, self.state, self.config, job)
        child.wait.assert_called_once()
        child.terminate.assert_not_called()
        cleanup.assert_called_once()
        self.assertTrue(child.stdout.closed)
        self.assertEqual(self.state["attempts"][0]["key"], pipeline.key(job))

    def test_interrupt_terminates_and_waits_before_cleanup(self):
        self.configure_command()
        events = []

        class InterruptedOutput(io.StringIO):
            def __next__(self):
                raise KeyboardInterrupt

        child = MagicMock()
        child.__enter__.return_value = child
        child.stdout = InterruptedOutput()
        child.poll.return_value = None
        child.terminate.side_effect = lambda: events.append("terminate")
        child.wait.side_effect = lambda: events.append("wait")
        with patch.object(pipeline.subprocess, "Popen", return_value=child), \
                patch.object(pipeline, "cleanup", side_effect=lambda: events.append("cleanup")), \
                redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.run_job(self.session, self.state, self.config, self.plan[1])
        self.assertEqual(events, ["terminate", "wait", "cleanup"])
        self.assertTrue(child.stdout.closed)

    def test_shared_comparison_rejects_wrong_reference_or_query(self):
        k_record = self.fake_completed(self.session, self.state, self.config, self.plan[0])
        self.state["completed"][pipeline.key(self.plan[0])] = k_record
        record = self.fake_completed(self.session, self.state, self.config, self.plan[1])
        output = Path(record["output"])
        expected = self.session / "expected_refs.csv"
        expected.write_bytes((output / "references.csv").read_bytes())
        self.config["references"]["BTAD_1shot"] = dict(path=str(expected))
        pipeline.validate_output(self.session, self.state, self.config, self.plan[1], output)
        pipeline.write_csv(output / "references.csv", ["Category", "Image Path"], [
            {"Category": "metal1", "Image Path": str(self.session / "wrong_normal.png")}])
        with self.assertRaisesRegex(ValueError, "exact locked K normal references"):
            pipeline.validate_output(self.session, self.state, self.config, self.plan[1], output)
        (output / "references.csv").write_bytes(expected.read_bytes())
        pipeline.write_csv(output / "common_image_scores.csv",
                           ["Category", "Image Path", "Label", "Image Score"], [
                               {"Category": "metal1", "Image Path": str(self.session / "other_query.png"),
                                "Label": 1, "Image Score": .75}])
        with self.assertRaisesRegex(ValueError, "different queries or labels"):
            pipeline.validate_output(self.session, self.state, self.config, self.plan[1], output)

    def test_seed222_modes_cannot_silently_change_normal_references(self):
        seg, cls = [dict(dataset="DTD", shot=1, variant=variant, role="official_retest")
                    for variant in pipeline.OFFICIAL_VARIANTS]
        seg_record = self.fake_completed(self.session, self.state, self.config, seg)
        self.state["completed"][pipeline.key(seg)] = seg_record
        cls_record = self.fake_completed(self.session, self.state, self.config, cls)
        output = Path(cls_record["output"])
        pipeline.validate_output(self.session, self.state, self.config, cls, output)
        pipeline.write_csv(output / "references.csv", ["Category", "Image Path"], [
            {"Category": "01", "Image Path": str(self.session / "other_normal.png")}])
        with self.assertRaisesRegex(ValueError, "different references"):
            pipeline.validate_output(self.session, self.state, self.config, cls, output)


if __name__ == "__main__":
    unittest.main()
