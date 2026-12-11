"""Acceptance tests for the dispatch-curtailment event verification desk.

Covers the requirements from the task:
* a 48-sample sealed pack mixing notified dispatch windows with never-notified
  natural plateaus (rated saturation / cloud shadow), which are never routed
  through the compensation channel;
* one mixed batch over notified + natural windows, with station-order
  shuffling, matching single-station inference within 0.03 kWh per event;
* the eligible 件号 set reproduced exactly by reverse-applying the difference
  formula;
* the 4-core / 1.4 s / 800_000-period batch performance line.
"""

import contextlib
import io
import json
import os
import unittest

from inverter_workbench import data, dispatch
from inverter_workbench.cli import main as cli_main
from inverter_workbench.dispatch import (
    BATCH_VS_SINGLE_ENERGY_TOL_KWH,
    VERDICT_DISPATCH,
    VERDICT_NATURAL_PLATEAU,
    VERDICT_NATURAL_SATURATION,
    VERDICT_PENDING,
    compute_case_ledger,
    reverse_recompute,
    review_case,
    verify_cases,
    verify_sealed_package,
)
from inverter_workbench.model import LinearPowerModel
from inverter_workbench.sealed import (
    BULK_CASE_COUNT,
    BULK_PERIOD_COUNT,
    BULK_WORKERS,
    SEALED_COUNT,
    build_sealed_package,
    load_sealed_package,
    make_bulk_rows,
    run_verification_benchmark,
)

FIXTURE_PATH = os.path.join(os.path.dirname(__file__), "fixtures",
                           "sealed_package_48.json")


class SealedPackageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = build_sealed_package()

    def test_pack_contains_exactly_48_sealed_samples(self):
        self.assertEqual(self.package["count"], SEALED_COUNT)
        self.assertEqual(len(self.package["cases"]), 48)
        ids = [c["case_id"] for c in self.package["cases"]]
        self.assertEqual(len(set(ids)), 48)
        self.assertTrue(all(cid.startswith("SEAL-") for cid in ids))

    def test_pack_is_deterministic_and_matches_json_fixture(self):
        again = build_sealed_package()
        self.assertEqual(json.dumps(again, sort_keys=True),
                         json.dumps(self.package, sort_keys=True))
        self.assertTrue(os.path.exists(FIXTURE_PATH))
        on_disk = load_sealed_package(FIXTURE_PATH)
        self.assertEqual(json.dumps(on_disk, sort_keys=True),
                         json.dumps(self.package, sort_keys=True))

    def test_every_case_has_the_three_evidence_sources(self):
        for case in self.package["cases"]:
            self.assertIn(case["case_id"], self.package["manifest"]["expected"])
            self.assertIsNotNone(case["rated_capacity_kw"])
            self.assertGreater(len(case["periods"]), 0)
            for p in case["periods"]:
                for key in ("irradiance_wm2", "temperature_c",
                            "observed_power_kw"):
                    self.assertIn(key, p)
            if case["notice"] is not None:
                for key in ("notice_id", "station_id", "limit_kw",
                            "coverage_start", "coverage_end"):
                    self.assertIn(key, case["notice"])

    def test_pack_mixes_notified_and_never_notified_natural_windows(self):
        scenarios = {c["scenario"] for c in self.package["cases"]}
        self.assertIn("dispatch_confirmed", scenarios)
        self.assertIn("natural_rated", scenarios)
        self.assertIn("natural_cloud", scenarios)
        self.assertTrue(any(s.startswith("pending_") for s in scenarios))
        no_notice = [c for c in self.package["cases"] if c["notice"] is None]
        # 12 rated-saturation + 10 cloud-shadow samples have no notification.
        self.assertEqual(len(no_notice), 22)
        self.assertGreaterEqual(len(no_notice), 10)
        for case in no_notice:
            self.assertIn(case["scenario"],
                          ("natural_rated", "natural_cloud"))


class AdjudicationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = build_sealed_package()
        cls.model = dispatch.build_unclipped_model()
        cls.verification = verify_sealed_package(cls.model, cls.package)
        cls.report = cls.verification["report"]
        cls.by_id = {r["case_id"]: r for r in cls.report["results"]}
        cls.expected = cls.package["manifest"]["expected"]

    def test_all_acceptance_criteria_pass(self):
        self.assertTrue(self.verification["all_criteria_met"],
                        msg=json.dumps(self.verification["criteria"], indent=1))

    def test_adjudication_matches_the_sealed_answer_key(self):
        self.assertEqual(self.verification["sealed_key_mismatches"], [])
        for cid, seal in self.expected.items():
            result = self.by_id[cid]
            self.assertEqual(result["verdict"], seal["verdict"], cid)
            self.assertEqual(result["eligible_for_claim"], seal["eligible"], cid)

    def test_exactly_the_20_confirmed_dispatches_are_eligible(self):
        eligible = self.report["eligible_case_ids"]
        expected_ids = sorted(
            cid for cid, seal in self.expected.items()
            if seal["verdict"] == VERDICT_DISPATCH)
        self.assertEqual(sorted(eligible), expected_ids)
        self.assertEqual(len(eligible), 20)
        for cid in eligible:
            r = self.by_id[cid]
            self.assertEqual(r["verdict"], VERDICT_DISPATCH)
            self.assertEqual(r["channel"], "compensation_claim")
            self.assertGreater(r["claimable_energy_kwh"], 0.0)
            self.assertEqual(r["claimable_energy_kwh"],
                             r["provisional_energy_kwh"])

    def test_never_notified_natural_plateaus_are_never_eligible(self):
        blocked = []
        for case in self.package["cases"]:
            if case["notice"] is not None:
                continue
            r = self.by_id[case["case_id"]]
            self.assertFalse(r["eligible_for_claim"], case["case_id"])
            self.assertEqual(r["claimable_energy_kwh"], 0.0)
            self.assertIn(r["verdict"],
                          (VERDICT_NATURAL_SATURATION,
                           VERDICT_NATURAL_PLATEAU))
            self.assertEqual(r["channel"], "blocked")
            blocked.append(case["case_id"])
        self.assertEqual(len(blocked), 22)
        self.assertEqual(self.verification["no_notice_eligible_ids"], [])

    def test_rated_saturation_is_distinguished_from_dispatch(self):
        for case in self.package["cases"]:
            if case["scenario"] != "natural_rated":
                continue
            r = self.by_id[case["case_id"]]
            self.assertEqual(r["verdict"], VERDICT_NATURAL_SATURATION)
            ev = r["evidence"]
            self.assertIsNone(ev["notice_id"])
            self.assertAlmostEqual(ev["observed_plateau_kw"],
                                   case["rated_capacity_kw"], delta=0.06)

    def test_pending_cases_are_held_out_of_the_claim_channel(self):
        pending = [c for c in self.package["cases"]
                   if c["scenario"].startswith("pending_")]
        self.assertEqual(len(pending), 6)
        for case in pending:
            r = self.by_id[case["case_id"]]
            self.assertEqual(r["verdict"], VERDICT_PENDING)
            self.assertFalse(r["eligible_for_claim"])
            self.assertEqual(r["claimable_energy_kwh"], 0.0)
            self.assertEqual(r["channel"], "review_queue")
            self.assertTrue(r["evidence"]["flags"])
            self.assertTrue(r["evidence"]["cause_reason"])

    def test_specific_evidence_flags_fire(self):
        def flag(cid):
            return " ".join(self.by_id[cid]["evidence"]["flags"])
        coverage_cases = [c["case_id"] for c in self.package["cases"]
                          if c["scenario"] == "pending_coverage"]
        mismatch_cases = [c["case_id"] for c in self.package["cases"]
                          if c["scenario"] == "pending_limit_mismatch"]
        no_headroom = [c["case_id"] for c in self.package["cases"]
                       if c["scenario"] == "pending_no_headroom"]
        station_mismatch = [c["case_id"] for c in self.package["cases"]
                            if c["scenario"] == "pending_station_mismatch"]
        for cid in coverage_cases:
            self.assertIn("notice_window_coverage", flag(cid))
        for cid in mismatch_cases:
            self.assertIn("plateau_not_tracking_notice_limit", flag(cid))
        for cid in no_headroom:
            self.assertIn("unclipped_model_shows_no_material_deficit",
                           flag(cid))
        for cid in station_mismatch:
            self.assertIn("notice_station_mismatch", flag(cid))

    def test_screen_keeps_three_sources_on_one_screen(self):
        first = self.report["results"][0]
        screen = dispatch.render_case_screen(first)
        self.assertIn("调度通知", screen)
        self.assertIn("设备额定", screen)
        self.assertIn("实际发电", screen)
        self.assertIn("差额公式", screen)
        drill = dispatch.render_drill(self.package["cases"][0], self.model)
        self.assertIn("功率曲线钻取", drill)
        self.assertIn("图例: o 实际发电量", drill)


class DifferenceFormulaTests(unittest.TestCase):
    def test_constant_model_gives_exact_formula_energy(self):
        # weights[0] is the bias feature (always 1); all other features vanish
        # from the weighted sum because their weights are zero.
        model = LinearPowerModel((2.0, 0.0, 0.0, 0.0, 0.0, 0.0))
        case = {
            "case_id": "UNIT-1", "station_id": "ST-U", "device_id": "INV-U",
            "interval_minutes": 60,  # dt = 1 h
            "rated_capacity_kw": 5.0, "notice": None,
            "periods": [
                {"irradiance_wm2": 100.0, "temperature_c": 20.0,
                 "observed_power_kw": 1.0}
                for _ in range(4)
            ],
        }
        ledger = compute_case_ledger(case, model)
        # 4 periods x 1 h x max(0, 2.0 - 1.0) kW = 4.0 kWh exactly.
        self.assertEqual(ledger["energy_kwh"], 4.0)
        result = review_case(case, model)
        # No notice -> natural plateau branch even though the toy model is
        # flat; the formula value itself is what the claim estimate uses.
        self.assertEqual(result["provisional_energy_kwh"], 4.0)
        self.assertFalse(result["eligible_for_claim"])

    def test_negative_deficit_is_clipped_to_zero(self):
        self.assertEqual(dispatch.difference_deficit_kw(0.8, 1.2), 0.0)
        self.assertEqual(dispatch.contribution_kwh(2.0, 1.0, 0.25), 0.25)

    def test_formula_is_documented(self):
        self.assertIn("max(0, P_unclipped", dispatch.CLAIM_FORMULA)


class BatchOrderInvarianceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = build_sealed_package()
        cls.cases = cls.package["cases"]
        cls.model = dispatch.build_unclipped_model()
        cls.batch = verify_cases(cls.cases, cls.model)
        cls.single = {c["case_id"]: review_case(c, cls.model) for c in cls.cases}

    def test_mixed_batch_matches_single_station_inference_exactly(self):
        # The mixed batch contains both notified and natural windows; each
        # event's estimate must equal the single-station reference.
        max_gap = 0.0
        for result in self.batch["results"]:
            gap = abs(result["provisional_energy_kwh"]
                      - self.single[result["case_id"]]["provisional_energy_kwh"])
            max_gap = max(max_gap, gap)
            self.assertLessEqual(gap, BATCH_VS_SINGLE_ENERGY_TOL_KWH)
        self.assertEqual(max_gap, 0.0)

    def test_shuffling_station_order_keeps_energies_within_0_03_kwh(self):
        base = dispatch.energy_by_case_id(self.batch)
        for seed in (1, 7, 42, 20261211):
            reordered = dispatch.shuffled_cases(self.cases, seed)
            self.assertEqual(sorted(c["case_id"] for c in reordered),
                             sorted(base))
            shuffled = verify_cases(reordered, self.model)
            shuffled_energy = dispatch.energy_by_case_id(shuffled)
            for cid, energy in base.items():
                self.assertLessEqual(
                    abs(shuffled_energy[cid] - energy),
                    BATCH_VS_SINGLE_ENERGY_TOL_KWH,
                    msg="seed=%s case=%s" % (seed, cid))
                self.assertEqual(
                    shuffled_energy[cid],
                    self.single[cid]["provisional_energy_kwh"])
            self.assertEqual(set(shuffled["eligible_case_ids"]),
                             set(self.batch["eligible_case_ids"]))

    def test_shuffling_station_blocks_is_invariant(self):
        # Reorder whole station blocks (a plant-level reorder), not just cases.
        stations = {}
        for case in self.cases:
            stations.setdefault(case["station_id"], []).append(case)
        rng = data.Lcg(999)
        block_ids = list(stations)
        for i in range(len(block_ids) - 1, 0, -1):
            j = rng.randint(0, i)
            block_ids[i], block_ids[j] = block_ids[j], block_ids[i]
        reordered = [c for sid in block_ids for c in stations[sid]]
        report = verify_cases(reordered, self.model)
        energies = dispatch.energy_by_case_id(report)
        for cid, ref in dispatch.energy_by_case_id(self.batch).items():
            self.assertLessEqual(abs(energies[cid] - ref),
                                 BATCH_VS_SINGLE_ENERGY_TOL_KWH)
        self.assertEqual(set(report["eligible_case_ids"]),
                         set(self.batch["eligible_case_ids"]))

    def test_loaded_json_fixture_is_order_invariant_too(self):
        package = load_sealed_package(FIXTURE_PATH)
        report = verify_cases(package["cases"], self.model)
        for case in package["cases"]:
            standalone = review_case(case, self.model)
            batched = next(r for r in report["results"]
                           if r["case_id"] == case["case_id"])
            self.assertLessEqual(
                abs(batched["provisional_energy_kwh"]
                    - standalone["provisional_energy_kwh"]),
                BATCH_VS_SINGLE_ENERGY_TOL_KWH)


class ReverseReconcileTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.package = build_sealed_package()
        cls.model = dispatch.build_unclipped_model()
        cls.report = verify_cases(cls.package["cases"], cls.model)
        cls.reconcile = reverse_recompute(cls.report)

    def test_eligible_ids_reverse_recompute_exact(self):
        self.assertTrue(self.reconcile["eligible_list_exact"])
        self.assertTrue(self.reconcile["eligible_set_exact"])
        self.assertTrue(self.reconcile["exact"])
        self.assertEqual(
            self.reconcile["eligible_case_ids_recomputed"],
            self.reconcile["eligible_case_ids_reported"])
        self.assertEqual(self.reconcile["energy_max_abs_diff_kwh"], 0.0)

    def test_independent_flat_period_recomputation_matches(self):
        # A second, independent regrouping straight from the flat mixed batch
        # raw period tuples must reproduce every event's formula energy.
        dt_by_case = {c["case_id"]: dispatch.interval_hours(c)
                     for c in self.package["cases"]}
        recomputed = {cid: 0.0 for cid in dt_by_case}
        for case in self.package["cases"]:
            for p in case["periods"]:
                pred = self.model.predict_sensors(
                    p["irradiance_wm2"], p["temperature_c"])
                recomputed[case["case_id"]] += dispatch.contribution_kwh(
                    pred, float(p["observed_power_kw"]),
                    dt_by_case[case["case_id"]])
        reported = dispatch.energy_by_case_id(self.report)
        for cid, energy in reported.items():
            self.assertAlmostEqual(recomputed[cid], energy, delta=1e-12)

        verdict_by_id = {r["case_id"]: r["verdict"]
                         for r in self.report["results"]}
        reverse_eligible = sorted(
            cid for cid, e in recomputed.items()
            if dispatch.claim_is_eligible(verdict_by_id[cid], e))
        self.assertEqual(sorted(self.report["eligible_case_ids"]),
                         reverse_eligible)

    def test_reconcile_detects_a_tampered_eligibility_list(self):
        tampered = json.loads(json.dumps(self.report))
        tampered["eligible_case_ids"].append("SEAL-999")
        rec = reverse_recompute(tampered)
        self.assertFalse(rec["eligible_list_exact"])
        self.assertFalse(rec["exact"])


class BatchPerformanceTests(unittest.TestCase):
    def test_800k_periods_in_1_4_seconds_on_4_cores(self):
        result = run_verification_benchmark(
            n_periods=BULK_PERIOD_COUNT, workers=BULK_WORKERS)
        self.assertEqual(result["workers"], 4)
        self.assertEqual(result["periods_checked"], 800_000)
        self.assertEqual(result["periods_target"], 800_000)
        self.assertLessEqual(result["elapsed_s"], result["limit_s"],
                            msg="%.3fs > 1.4s" % result["elapsed_s"])
        self.assertTrue(result["meets_performance_line"])

    def test_bulk_row_generator_has_exactly_800k_slots(self):
        rows = make_bulk_rows(BULK_PERIOD_COUNT, BULK_CASE_COUNT)
        self.assertEqual(len(rows), 800_000)
        self.assertEqual(len({r[0] for r in rows}), BULK_CASE_COUNT)


class CliIntegrationTests(unittest.TestCase):
    def test_json_report_contains_verification_and_passes(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--json"])
        self.assertEqual(rc, 0)
        report = json.loads(buf.getvalue())
        dv = report["dispatch_verification"]
        self.assertTrue(dv["all_criteria_met"])
        self.assertEqual(dv["sealed_count"], 48)
        self.assertEqual(dv["eligible_count"], 20)
        self.assertTrue(dv["reverse_reconcile"]["exact"])
        self.assertLessEqual(dv["batch_vs_single_max_diff_kwh"],
                             BATCH_VS_SINGLE_ENERGY_TOL_KWH)

    def test_case_drill_prints_screen_and_curve(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--case", "SEAL-001"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("件号 SEAL-001", out)
        self.assertIn("调度限发", out)
        self.assertIn("功率曲线钻取", out)

    def test_unknown_case_id_is_reported_gracefully(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--case", "SEAL-NOPE"])
        self.assertEqual(rc, 0)
        self.assertIn("未找到封样件号", buf.getvalue())

    def test_verify_bench_flag_reports_performance_line(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--verify-bench"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("800000 时段", out)
        self.assertIn("OK", out)

    def test_acceptance_gate_command_passes_and_exits_zero(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            rc = cli_main(["--acceptance"])
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("ACCEPTANCE: PASS", out)
        self.assertIn("[PASS] no_notice_natural_plateaus_blocked", out)
        self.assertIn("[PASS] batch_check_800k_periods_4cores_within_1_4s",
                      out)

    def test_package_level_public_api(self):
        import inverter_workbench as wb
        for name in ("verify_cases", "review_case", "reverse_recompute",
                     "build_sealed_package", "run_verification_benchmark",
                     "run_acceptance_gate"):
            self.assertTrue(hasattr(wb, name), name)


if __name__ == "__main__":
    unittest.main()
