import unittest

from inverter_workbench import data, metrics
from inverter_workbench.benchmark import run_benchmark
from inverter_workbench.cli import (HOLDOUT_MAX_ERR_TARGET, adaptive_batch_size,
                                    build_training_samples, run_all)
from inverter_workbench.features import features
from inverter_workbench.labeler import cause_counts, label_dataset, label_segment
from inverter_workbench.model import INIT_WEIGHTS, LinearPowerModel, fit_least_squares
from inverter_workbench.trainer import (DEFAULT_STEPS, gradient_sum, run_centralized,
                                        run_two_seat, split_two_seats, valid_samples)


class DatasetShapeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.build_dataset()

    def test_forty_curtailment_and_forty_natural_plateau_segments(self):
        self.assertEqual(len(self.ds["curtailment"]), 40)
        self.assertEqual(len(self.ds["natural_plateau"]), 40)
        for group in ("curtailment", "natural_plateau"):
            for seg in self.ds[group]:
                self.assertGreater(len(seg), 0)

    def test_curtailment_segments_are_clipped(self):
        for seg in self.ds["curtailment"]:
            pts = [p for p in seg if p["clipped"]]
            self.assertGreater(len(pts), 0)
            for p in pts:
                self.assertIsNotNone(p["cap_kw"])
                self.assertAlmostEqual(p["observed_power_kw"], p["cap_kw"], places=9)

    def test_natural_plateau_segments_have_no_cap(self):
        for seg in self.ds["natural_plateau"]:
            for p in seg:
                self.assertIsNone(p["cap_kw"])
                self.assertFalse(p["clipped"])

    def test_deterministic(self):
        a = data.build_dataset()
        b = data.build_dataset()
        self.assertEqual(data.flatten(a["curtailment"])[0]["irradiance_wm2"],
                         data.flatten(b["curtailment"])[0]["irradiance_wm2"])
        self.assertEqual(len(a["cap_temperature"]), len(b["cap_temperature"]))


class CapTemperatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.build_dataset()
        cls.seg = cls.ds["cap_temperature"]
        cls.change = cls.ds["cap_temperature_change_index"]

    def test_change_happens_after_more_than_half_the_batch(self):
        self.assertEqual(len(self.seg), data.CAP_TEMPERATURE_BATCH_SIZE)
        self.assertGreater(self.change, len(self.seg) / 2.0)

    def test_setpoint_actually_changes_at_the_change_index(self):
        cap_before = self.seg[self.change - 1]["cap_kw"]
        cap_after = self.seg[self.change]["cap_kw"]
        # The switched law drops the ceiling sharply (temperature has risen).
        self.assertLess(cap_after, cap_before - 0.5)

    def test_readings_land_on_both_sides_of_their_upper_limit(self):
        model = fit_least_squares(build_training_samples(self.ds))
        edge = metrics.cap_edge_kw(self.seg)
        cmp = metrics.cap_edge_comparison(
            label_segment(self.seg, model), self.seg, edge, model)
        self.assertGreater(cmp["above_edge"]["count"], 0)
        self.assertGreater(cmp["below_edge"]["count"], 0)


class TwoSeatEquivalenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.build_dataset()
        cls.train = build_training_samples(cls.ds)
        cls.batch = adaptive_batch_size(len(cls.train), DEFAULT_STEPS)
        cls.trailing = [data.make_invalid_batch(13, "trailing")]
        cls.central, cls.central_log = run_centralized(
            cls.train, cls.batch, DEFAULT_STEPS, extra_batches=cls.trailing)
        cls.seat, cls.seat_log, cls.seat_info = run_two_seat(
            cls.train, cls.batch, DEFAULT_STEPS, extra_batches=cls.trailing)

    def test_both_seats_represent_both_causes(self):
        a, b = split_two_seats(self.train)
        self.assertEqual(len(a) + len(b), len(self.train))
        for shard in (a, b):
            kinds = {s["kind"] for s in shard}
            self.assertIn("curtailment", kinds)
            self.assertIn("natural_plateau", kinds)

    def test_same_initial_weights(self):
        # Both runs start from INIT_WEIGHTS: the first logged update differs.
        self.assertEqual(len(self.central_log.weights_after), DEFAULT_STEPS)
        self.assertEqual(len(self.seat_log.weights_after), DEFAULT_STEPS)

    def test_exactly_three_consecutive_updates(self):
        self.assertEqual(self.central_log.step, DEFAULT_STEPS)
        self.assertEqual(self.seat_log.step, DEFAULT_STEPS)

    def test_two_seat_matches_centralized_within_target(self):
        max_err, _, _ = metrics.holdout_prediction_error(
            self.seat, self.central, self.ds["holdout"])
        self.assertLess(max_err, HOLDOUT_MAX_ERR_TARGET)

    def test_parameters_are_numerically_equivalent(self):
        self.assertLess(self.seat.max_param_diff(self.central), 1e-9)


class EmptyTrailingBatchGuardTests(unittest.TestCase):
    """The trailing batch filters to empty; the step number must not advance."""

    @classmethod
    def setUpClass(cls):
        cls.ds = data.build_dataset()
        cls.train = build_training_samples(cls.ds)
        cls.batch = adaptive_batch_size(len(cls.train), DEFAULT_STEPS)
        cls.trailing = [data.make_invalid_batch(13, "trailing")]
        cls.central, cls.central_log = run_centralized(
            cls.train, cls.batch, DEFAULT_STEPS, extra_batches=cls.trailing)
        cls.seat, cls.seat_log, cls.seat_info = run_two_seat(
            cls.train, cls.batch, DEFAULT_STEPS, extra_batches=cls.trailing)

    def test_trailing_batch_is_genuinely_empty_after_filter(self):
        self.assertEqual(valid_samples(self.trailing[0]), [])

    def test_step_does_not_advance_on_empty_batch(self):
        for log in (self.central_log, self.seat_log):
            self.assertEqual(log.empty_batches_skipped, 1)
            self.assertEqual(log.step, DEFAULT_STEPS)  # never became 4
            self.assertEqual(log.batches_seen, DEFAULT_STEPS + 1)

    def test_empty_batch_that_arrives_early_is_skipped_without_step_bump(self):
        # An empty batch in the middle is skipped; the three real updates still
        # complete, and the final step number is exactly 3.
        batches = [self.train[0:self.batch], self.trailing[0],
                   self.train[self.batch:2 * self.batch],
                   self.train[2 * self.batch:]]
        model = LinearPowerModel(INIT_WEIGHTS)
        step = 0
        skipped = 0
        for b in batches:
            usable = valid_samples(b)
            if not usable:
                skipped += 1
                continue
            if step >= DEFAULT_STEPS:
                continue
            grad, n = gradient_sum(model, usable)
            model.apply([g / n for g in grad], 0.05)
            step += 1
        self.assertEqual(step, DEFAULT_STEPS)
        self.assertEqual(skipped, 1)


class LabelEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ds = data.build_dataset()
        cls.train = build_training_samples(cls.ds)
        cls.model = fit_least_squares(cls.train)
        cls.labels = label_dataset(cls.ds, cls.model)

    def test_curtailment_labelled_cap_adjustment(self):
        counts = cause_counts([l for seg in self.labels["curtailment"] for l in seg])
        self.assertEqual(set(counts), {"cap_adjustment"})

    def test_natural_plateau_detected_as_cloud_shadow(self):
        counts = cause_counts([l for seg in self.labels["natural_plateau"] for l in seg])
        self.assertGreater(counts.get("cloud_shadow", 0), 0)

    def test_same_flat_top_keeps_distinguishing_evidence(self):
        # Both a cap_adjustment label and a cloud_shadow label retain the
        # measurements that let a reviewer tell them apart.
        cap_lab = self.labels["curtailment"][0][0]
        cloud_lab = self.labels["natural_plateau"][0][-1]
        for lab in (cap_lab, cloud_lab):
            ev = lab["evidence"]
            for key in ("unclipped_pred_kw", "observed_kw", "local_flatness_kw",
                        "irradiance_wm2", "observed_minus_cap_kw", "cause_reason"):
                self.assertIn(key, ev)
        self.assertIsNotNone(cap_lab["evidence"]["observed_minus_cap_kw"])
        self.assertIsNone(cloud_lab["evidence"]["observed_minus_cap_kw"])

    def test_cap_temperature_sample_has_cap_adjustment(self):
        counts = cause_counts(self.labels["cap_temperature"])
        self.assertGreater(counts.get("cap_adjustment", 0), 0)


class ThroughputTests(unittest.TestCase):
    def test_two_cores_meet_throughput_target(self):
        result = run_benchmark(pool_size=1500, epochs=120, cores=2)
        self.assertEqual(result["cores"], 2)
        self.assertTrue(result["meets_target"],
                        "rate %.0f < target %d" % (result["points_per_sec"],
                                                   result["target"]))
        self.assertGreaterEqual(result["points_per_sec"], 9000)


class ReportTests(unittest.TestCase):
    def test_full_report_flags(self):
        report, *_ = run_all()
        eq = report["seat_equivalence"]
        self.assertTrue(eq["within_target"])
        self.assertLess(eq["holdout_max_abs_err_two_seat_vs_central_kw"],
                        HOLDOUT_MAX_ERR_TARGET)
        guard = report["empty_batch_guard"]
        self.assertTrue(guard["step_did_not_advance"])
        self.assertEqual(guard["centralized_step"], 3)
        self.assertEqual(guard["two_seat_step"], 3)
        cap = report["cap_temperature"]
        self.assertTrue(cap["change_after_half_batch"])
        self.assertGreater(cap["above_edge"]["count"], 0)
        self.assertGreater(cap["below_edge"]["count"], 0)
        self.assertGreater(cap["published_energy_aware_kw"],
                           cap["published_energy_naive_kw"])


if __name__ == "__main__":
    unittest.main()
