"""CPU contracts for atomic shared-mode scheduling; workers are simulated."""

from contextlib import redirect_stdout
import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "dictas_shared_pipeline", ROOT / "Reference/DictAS/run_official_comparison.py")
pipeline = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(pipeline)


class SharedSchedulerContracts(unittest.TestCase):
    def setUp(self):
        temporary_root = ROOT / "results/static_checks"
        temporary_root.mkdir(parents=True, exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="dictas_shared_", dir=temporary_root)
        self.addCleanup(self.temporary.cleanup)
        self.session = Path(self.temporary.name).resolve()
        self.pair = pipeline.jobs("official")[:2]
        self.state = dict(complete=False, phase="initializing", current=None,
                          completed={}, attempts=[], error=None)
        self.config = dict(jobs=self.pair, weights={}, references={}, device_id=0,
                           python_executable="E:/DictAS/python.exe", pretrained_path="clip.pt",
                           shared_modes=True, verification_cache=str(self.session / "verification"))
        self.synthetic_index = 0

    @staticmethod
    def argument(args, name):
        return args[args.index(name) + 1]

    def command_config(self):
        inputs = self.session / "inputs"
        inputs.mkdir(exist_ok=True)
        weights, references = {}, {}
        for source in ("visa", "mvtec"):
            path = inputs / f"train_{source}.pth"
            path.write_bytes(b"synthetic checkpoint; never loaded")
            weights[source] = dict(path=str(path), sha256=pipeline.digest(path))
        for dataset in pipeline.DATASETS:
            for shot in pipeline.SHOTS:
                path = inputs / f"{dataset}_{shot}.csv"
                pipeline.write_csv(path, ["Category", "Image Path"], [
                    {"Category": "01", "Image Path": str(self.session / "normal.png")}])
                references[f"{dataset}_{shot}shot"] = dict(path=str(path), sha256=pipeline.digest(path))
        return dict(self.config, weights=weights, references=references)

    def write_mode_output(self, output, job, reference_name="normal.png"):
        output.mkdir(parents=True, exist_ok=False)
        pipeline.write_json(output / "experiment_config.json", dict(job, synthetic=True))
        pipeline.write_json(output / "common_evaluation.json", dict(image_size=518, synthetic=True))
        pipeline.write_csv(output / "references.csv", ["Category", "Image Path"], [
            {"Category": "01", "Image Path": str(self.session / reference_name)}])
        pipeline.write_csv(output / "common_metrics.csv", ["Category", *pipeline.METRICS], [
            dict(Category="01", **{metric: 50 for metric in pipeline.METRICS}),
            dict(Category="Mean", **{metric: 50 for metric in pipeline.METRICS})])
        pipeline.write_csv(output / "common_image_scores.csv",
                           ["Category", "Image Path", "Label", "Image Score"], [
                               {"Category": "01", "Image Path": str(self.session / "good.png"),
                                "Label": 0, "Image Score": .25},
                               {"Category": "01", "Image Path": str(self.session / "bad.png"),
                                "Label": 1, "Image Score": .75}])
        native_name = f"results_{'visa' if job['dataset'] == 'Visa' else job['dataset']}.csv"
        native_fields = ("auroc_sp", "ap_sp", "f1_sp", "auroc_px", "ap_px", "f1_px")
        pipeline.write_csv(output / native_name, ["objects", *native_fields], [
            dict(objects="01", **{metric: 50 for metric in native_fields}),
            dict(objects="mean", **{metric: 50 for metric in native_fields})])

    def completed_record(self, session, state, config, job):
        self.synthetic_index += 1
        output = session / "synthetic" / f"output{self.synthetic_index:03d}"
        self.write_mode_output(output, job)
        names = [path.name for path in output.iterdir() if path.is_file()]
        return dict(job, output=str(output), artifacts={name: pipeline.digest(output / name) for name in names})

    def completed_pair(self, session, state, config, pair):
        return {pipeline.key(job): self.completed_record(session, state, config, job) for job in pair}

    def worker(self, *, complete=True, passed=True, full=True, cls_reference="normal.png", code=0):
        """A successful/failing child writes tiny evaluator receipts, never loads a model."""
        children = []

        def launch(args, **kwargs):
            output = Path(self.argument(args, "--save_path"))
            output.mkdir(parents=True, exist_ok=False)
            pipeline.write_json(output / "run_status.json", dict(complete=complete))
            pipeline.write_json(output / "shared_verification.json", dict(passed=passed, full_condition_checked=full))
            for mode, job in zip(("seg", "cls"), self.pair):
                self.write_mode_output(output / mode, job,
                                       reference_name=cls_reference if mode == "cls" else "normal.png")
            child = MagicMock()
            child.__enter__.return_value = child
            child.stdout = io.StringIO("synthetic shared worker\n")
            child.wait.return_value = code
            child.poll.return_value = code
            children.append(child)
            return child

        return launch, children

    def run_real_pair_with_fake_worker(self, **options):
        launch, children = self.worker(**options)
        with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                patch.object(pipeline, "cleanup") as cleanup, redirect_stdout(io.StringIO()):
            records = pipeline.run_shared_pair(self.session, self.state, self.command_config(), self.pair)
        cleanup.assert_called_once()
        children[0].wait.assert_called_once()
        self.assertTrue(children[0].stdout.closed)
        return records

    def test_logical_jobs_are_paired_without_merging_seeds_or_k(self):
        for scope, physical, logical in (("all", 75, 132), ("official", 21, 42), ("common", 54, 90)):
            with self.subTest(scope=scope):
                groups = list(pipeline.grouped_jobs(pipeline.jobs(scope)))
                self.assertEqual(len(groups), physical)
                self.assertEqual(sum(map(len, groups)), logical)
                for group in groups:
                    if len(group) == 1:
                        self.assertEqual(group[0]["variant"], "K")
                    else:
                        first, second = group
                        self.assertEqual(second, dict(first, variant=first["variant"].removesuffix("_seg") + "_cls"))
                        self.assertEqual(pipeline.job_seed(first), pipeline.job_seed(second))
        common = list(pipeline.grouped_jobs(pipeline.jobs("common")))
        self.assertEqual([len(group) for group in common[:3]], [1, 2, 2])
        self.assertEqual([pipeline.job_seed(group[0]) for group in common[:3]], [10, 10, 222])
        self.assertTrue(all(group[0]["role"] == "official_retest"
                            for group in list(pipeline.grouped_jobs(pipeline.jobs("all")))[:21]))

    def test_invalid_pair_identity_or_mode_order_is_rejected(self):
        invalid = ([self.pair[1]], [self.pair[0]], list(reversed(self.pair)),
                   [self.pair[0], dict(self.pair[1], shot=2)],
                   [self.pair[0], dict(self.pair[1], dataset="MPDD")],
                   [self.pair[0], dict(self.pair[1], role="common_six")],
                   [self.pair[0], dict(self.pair[1], variant="DictAS_Kref222_cls")])
        for plan in invalid:
            with self.subTest(plan=plan), self.assertRaises(ValueError):
                list(pipeline.grouped_jobs(plan))

    def test_shared_command_preserves_weights_refs_seed_and_evaluation(self):
        config = self.command_config()
        pairs = [self.pair, pipeline.jobs("common")[1:3], pipeline.jobs("common")[3:5]]
        for pair in pairs:
            with self.subTest(pair=pair):
                baseline = pipeline.command(config, pair[0], self.session / "new")
                combined = pipeline.shared_command(config, pair, self.session / "new")
                self.assertEqual(Path(combined[2]).name, "test_shared_modes.py")
                self.assertNotIn("--TEST_For_BESTSEGMENTATION", combined)
                self.assertEqual(self.argument(combined, "--verification_cache"), config["verification_cache"])
                for name in ("--dataset", "--k_shot", "--seed", "--checkpoint_path",
                             "--image_size", "--common_evaluation_size", "--data_protocol"):
                    self.assertEqual(self.argument(combined, name), self.argument(baseline, name))
                if "--reference_csv" in baseline:
                    self.assertEqual(self.argument(combined, "--reference_csv"), self.argument(baseline, "--reference_csv"))
                else:
                    self.assertNotIn("--reference_csv", combined)

    def test_full_parity_pair_returns_two_receipts_without_partial_adoption(self):
        records = self.run_real_pair_with_fake_worker()
        self.assertEqual(set(records), {pipeline.key(job) for job in self.pair})
        self.assertEqual(self.state["completed"], {})
        parents = {Path(record["output"]).parent for record in records.values()}
        self.assertEqual(len(parents), 1)
        for record in records.values():
            pipeline.verify_record(record, self.session)
            self.assertIn(str(Path("..") / "shared_verification.json"), record["artifacts"])

    def test_incomplete_failed_or_partial_parity_receipts_never_adopt_results(self):
        for option in ({"complete": False}, {"passed": False}, {"full": False}):
            with self.subTest(option=option):
                launch, children = self.worker(**option)
                with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                        patch.object(pipeline, "cleanup") as cleanup, redirect_stdout(io.StringIO()):
                    with self.assertRaisesRegex(ValueError, "full-condition parity receipt"):
                        pipeline.run_shared_pair(self.session, self.state, self.command_config(), self.pair)
                self.assertEqual(self.state["completed"], {})
                cleanup.assert_called_once()
                children[0].wait.assert_called_once()

    def test_bad_cls_identity_cannot_commit_successful_seg_half(self):
        launch, _ = self.worker(cls_reference="wrong_normal.png")
        with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                patch.object(pipeline, "cleanup"), redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "different references"):
                pipeline.execute_shared(self.session, self.state, self.command_config())
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["phase"], "stopped")
        self.assertEqual(saved["completed"], {})
        self.assertEqual(saved["current_pair"], self.pair)

    def test_success_adopts_both_modes_atomically(self):
        launch, _ = self.worker()
        with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                patch.object(pipeline, "cleanup"), redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, self.state, self.command_config())
        self.assertTrue(self.state["complete"])
        self.assertEqual(set(self.state["completed"]), {pipeline.key(job) for job in self.pair})
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(len(saved["completed"]), 2)
        self.assertIsNone(saved["current_pair"])

    def test_resume_skips_both_complete_outputs_after_sha_checks(self):
        records = self.run_real_pair_with_fake_worker()
        self.state["completed"].update(records)
        with patch.object(pipeline, "run_shared_pair") as run, redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, self.state, self.command_config())
        run.assert_not_called()
        self.assertTrue(self.state["complete"])

    def test_changed_pair_receipt_blocks_resume(self):
        records = self.run_real_pair_with_fake_worker()
        self.state["completed"].update(records)
        parent = Path(next(iter(records.values()))["output"]).parent
        pipeline.write_json(parent / "shared_verification.json", dict(passed=False, full_condition_checked=True))
        with patch.object(pipeline, "run_shared_pair") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Completed output changed"):
                pipeline.execute(self.session, self.state, self.command_config())
        run.assert_not_called()

    def test_half_complete_pair_restarts_both_in_fresh_output_without_mixing(self):
        records = self.run_real_pair_with_fake_worker()
        old_seg = records[pipeline.key(self.pair[0])]
        old_cls = records[pipeline.key(self.pair[1])]
        self.state["completed"][pipeline.key(self.pair[0])] = old_seg
        launch, _ = self.worker()
        with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                patch.object(pipeline, "cleanup"), redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, self.state, self.command_config())
        new_records = self.state["completed"]
        self.assertEqual(len(new_records), 2)
        self.assertTrue(self.state["complete"])
        self.assertEqual(len(self.state["attempts"]), 2)
        self.assertEqual({Path(record["output"]).parent for record in new_records.values()},
                         {Path(new_records[pipeline.key(self.pair[0])]["output"]).parent})
        for previous in (old_seg, old_cls):
            pipeline.verify_record(previous, self.session)
            self.assertNotEqual(previous["output"], new_records[pipeline.key(previous)]["output"])

    def test_changed_completed_half_is_checked_before_rerunning_pair(self):
        records = self.run_real_pair_with_fake_worker()
        seg_key = pipeline.key(self.pair[0])
        self.state["completed"][seg_key] = records[seg_key]
        (Path(records[seg_key]["output"]) / "common_metrics.csv").write_text("corrupt", encoding="utf-8")
        with patch.object(pipeline, "run_shared_pair") as run, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(ValueError, "Completed output changed"):
                pipeline.execute(self.session, self.state, self.command_config())
        run.assert_not_called()

    def test_pair_failure_stops_before_any_common_job_then_resume_crosses_boundary(self):
        self.config["jobs"] = pipeline.jobs("all")
        official_last = list(pipeline.grouped_jobs(self.config["jobs"]))[20]
        seen = []

        def fail_at_last_pair(session, state, config, pair):
            seen.append(pair)
            if pair == official_last:
                raise RuntimeError("synthetic final official pair failure")
            return self.completed_pair(session, state, config, pair)

        with patch.object(pipeline, "run_shared_pair", side_effect=fail_at_last_pair), \
                patch.object(pipeline, "run_job") as single, patch.object(pipeline, "summarize"), \
                redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "final official pair failure"):
                pipeline.execute(self.session, self.state, self.config)
        single.assert_not_called()
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["current_pair"], official_last)
        self.assertEqual(len(saved["completed"]), 40)
        self.assertTrue(all(pair[0]["role"] == "official_retest" for pair in seen))
        resumed = []

        def remaining_pair(session, state, config, pair):
            resumed.append(pair)
            return self.completed_pair(session, state, config, pair)

        def remaining_single(session, state, config, job):
            resumed.append([job])
            return self.completed_record(session, state, config, job)

        with patch.object(pipeline, "run_shared_pair", side_effect=remaining_pair), \
                patch.object(pipeline, "run_job", side_effect=remaining_single), \
                patch.object(pipeline, "summarize"), redirect_stdout(io.StringIO()):
            pipeline.execute(self.session, saved, self.config)
        self.assertEqual(resumed, list(pipeline.grouped_jobs(self.config["jobs"]))[20:])
        self.assertEqual(resumed[0], official_last)
        self.assertEqual(resumed[1][0]["variant"], "K")
        self.assertEqual(resumed[1][0]["role"], "common_six")
        self.assertTrue(saved["complete"])
        self.assertEqual(len(saved["completed"]), 132)

    def test_interruption_records_whole_pair_without_committing_a_half(self):
        with patch.object(pipeline, "run_shared_pair", side_effect=KeyboardInterrupt), \
                patch.object(pipeline, "run_job") as single, redirect_stdout(io.StringIO()):
            with self.assertRaises(KeyboardInterrupt):
                pipeline.execute(self.session, self.state, self.config)
        single.assert_not_called()
        saved = pipeline.read_json(self.session / "run_status.json")
        self.assertEqual(saved["phase"], "stopped")
        self.assertEqual(saved["current_pair"], self.pair)
        self.assertEqual(saved["error"], "KeyboardInterrupt")
        self.assertEqual(saved["completed"], {})

    def test_failed_child_is_waited_and_cleanup_runs_before_failure(self):
        launch, children = self.worker(code=1)
        with patch.object(pipeline.subprocess, "Popen", side_effect=launch), \
                patch.object(pipeline, "cleanup") as cleanup, redirect_stdout(io.StringIO()):
            with self.assertRaisesRegex(RuntimeError, "remaining tests stopped"):
                pipeline.run_shared_pair(self.session, self.state, self.command_config(), self.pair)
        children[0].wait.assert_called_once()
        cleanup.assert_called_once()
        self.assertEqual(self.state["completed"], {})

    def test_child_interrupt_terminates_waits_and_cleans_before_next_job(self):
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
                pipeline.run_shared_pair(self.session, self.state, self.command_config(), self.pair)
        self.assertEqual(events, ["terminate", "wait", "cleanup"])
        self.assertTrue(child.stdout.closed)
        self.assertEqual(self.state["completed"], {})


if __name__ == "__main__":
    unittest.main()
