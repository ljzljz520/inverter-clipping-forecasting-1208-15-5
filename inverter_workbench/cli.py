"""End-to-end workbench run + command-line entry point."""

import argparse
import json
import sys

from . import data, metrics
from .benchmark import run_benchmark
from .dispatch import (render_board, render_drill,
                       verification_summary, verify_sealed_package)
from .labeler import label_dataset
from .model import fit_least_squares
from .sealed import (render_acceptance_gate, run_acceptance_gate,
                     run_verification_benchmark)
from .trainer import (DEFAULT_LR, DEFAULT_STEPS,
                      run_centralized, run_two_seat)

make_invalid_batch = data.make_invalid_batch

HOLDOUT_MAX_ERR_TARGET = 0.025  # kW


def adaptive_batch_size(n_samples, steps=DEFAULT_STEPS):
    """Batch size so that exactly `steps` real batches fill the budget: the
    trailing (invalid) batch then arrives after the budget is used."""
    return max(1, -(-n_samples // steps))  # ceil division


def build_training_samples(dataset):
    """All saturated samples (both causes) form the shared training pool."""
    train = data.flatten(dataset["curtailment"]) + data.flatten(dataset["natural_plateau"])
    return train


def run_all(dataset=None, batch_size=None, max_steps=DEFAULT_STEPS,
            lr=DEFAULT_LR, trailing_invalid_points=13, seed=data.SEED):
    dataset = dataset or data.build_dataset(seed)
    train = build_training_samples(dataset)
    if batch_size is None:
        batch_size = adaptive_batch_size(len(train), max_steps)
    # Trailing batch that the filter reduces to empty -- must not bump the step.
    trailing = [make_invalid_batch(trailing_invalid_points, "trailing")]

    central_model, central_log = run_centralized(
        train, batch_size, max_steps, lr, extra_batches=trailing)
    seat_model, seat_log, seat_info = run_two_seat(
        train, batch_size, max_steps, lr, extra_batches=trailing)

    # Converged least-squares fit of the unclipped surface, used for labeling
    # and for the upper-limit-edge comparison. (The 3-step SGD runs above are
    # deliberately tiny and exist to prove centralized/two-seat equivalence.)
    label_model = fit_least_squares(train)

    holdout = dataset["holdout"]
    # THE required check: two-seat (same init, 3 steps) vs the centralized
    # 3-step run, scored on unclipped holdout points. Both start from the same
    # initial weights, so any sharding/aggregation mistake shows up here.
    seats_vs_central = metrics.holdout_prediction_error(seat_model, central_model, holdout)
    params_diff = seat_model.max_param_diff(central_model)
    # Informational only: how far the tiny 3-step run is from the converged fit.
    central_vs_converged = metrics.holdout_prediction_error(central_model, label_model, holdout)

    labels = label_dataset(dataset, label_model)
    cap_seg = dataset["cap_temperature"]
    edge = metrics.cap_edge_kw(cap_seg)
    cap_cmp = metrics.cap_edge_comparison(labels["cap_temperature"], cap_seg, edge, label_model)

    # Dispatch-curtailment event verification desk on the 48 sealed samples:
    # mixed-batch inference vs single-station reference, shuffle invariance and
    # the difference-formula reverse reconciliation.
    sealed_verification = verify_sealed_package(label_model)
    dispatch_report = verification_summary(sealed_verification)

    report = {
        "seed": seed,
        "train_points_total": len(train),
        "batch_size": batch_size,
        "centralized": central_log.as_dict(),
        "two_seat": {**seat_log.as_dict(), **seat_info},
        "empty_batch_guard": {
            "centralized_step": central_log.step,
            "two_seat_step": seat_log.step,
            "centralized_empty_skipped": central_log.empty_batches_skipped,
            "two_seat_empty_skipped": seat_log.empty_batches_skipped,
            "trailing_invalid_points": trailing_invalid_points,
            "step_did_not_advance": (
                central_log.step == max_steps and seat_log.step == max_steps and
                central_log.empty_batches_skipped >= 1 and
                seat_log.empty_batches_skipped >= 1),
        },
        "seat_equivalence": {
            "max_param_diff_two_seat_vs_central": params_diff,
            "holdout_max_abs_err_two_seat_vs_central_kw": seats_vs_central[0],
            "holdout_mean_abs_err_two_seat_vs_central_kw": seats_vs_central[1],
            "holdout_max_abs_err_central_vs_converged_kw": central_vs_converged[0],
            "target_kw": HOLDOUT_MAX_ERR_TARGET,
            "within_target": seats_vs_central[0] < HOLDOUT_MAX_ERR_TARGET,
        },
        "label_counts": metrics.summarize_labels(labels),
        "cap_temperature": {
            "change_index": dataset["cap_temperature_change_index"],
            "batch_size": len(cap_seg),
            "change_after_half_batch": dataset["cap_temperature_change_index"] > len(cap_seg) / 2.0,
            **cap_cmp,
        },
        "dispatch_verification": dispatch_report,
    }
    return report, dataset, central_model, seat_model, label_model


def main(argv=None):
    ap = argparse.ArgumentParser(description="Inverter clipping-label workbench")
    ap.add_argument("--seed", type=int, default=data.SEED)
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default: adaptive so 3 real batches fill the step budget")
    ap.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    ap.add_argument("--lr", type=float, default=DEFAULT_LR)
    ap.add_argument("--bench", action="store_true", help="run throughput benchmark")
    ap.add_argument("--verify-bench", action="store_true",
                    help="run the 4-core / 800k-period batch verification timing")
    ap.add_argument("--acceptance", action="store_true",
                    help="run the full feature acceptance gate (sealed 48 + "
                         "equivalence/reconcile + 800k perf) and exit non-zero on failure")
    ap.add_argument("--case", default=None, metavar="CASE_ID",
                    help="drill into one sealed event 件号, e.g. SEAL-001")
    ap.add_argument("--json", action="store_true", help="emit the report as JSON")
    args = ap.parse_args(argv)

    if args.acceptance:
        gate = run_acceptance_gate()
        if args.json:
            print(json.dumps(gate, indent=2, ensure_ascii=False))
        else:
            print(render_acceptance_gate(gate))
        return 0 if gate["all_pass"] else 1

    report, dataset, _central, _seat, label_model = run_all(
        batch_size=args.batch_size, max_steps=args.steps,
        lr=args.lr, seed=args.seed)
    if args.bench:
        report["throughput"] = run_benchmark()
    if args.verify_bench:
        report["verification_throughput"] = run_verification_benchmark()

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        _print_human(report)
        if args.case:
            _print_case_drill(args.case, label_model)
    return 0


def _print_case_drill(case_id, model):
    from .sealed import build_sealed_package
    package = build_sealed_package()
    case = next((c for c in package["cases"] if c["case_id"] == case_id), None)
    if case is None:
        print("\n未找到封样件号 %s（封样共 %d 件，ID 形如 SEAL-001）"
              % (case_id, package["count"]))
        return
    print("\n" + render_drill(case, model))


def _print_human(report):
    print("Inverter clipping-label workbench")
    print("=" * 40)
    print("training points (both causes):", report["train_points_total"])
    print("centralized steps:", report["centralized"]["step"],
          "| empty batches skipped:", report["centralized"]["empty_batches_skipped"])
    print("two-seat steps:", report["two_seat"]["step"],
          "| empty batches skipped:", report["two_seat"]["empty_batches_skipped"])
    print("step did NOT advance on empty trailing batch:",
          report["empty_batch_guard"]["step_did_not_advance"])
    eq = report["seat_equivalence"]
    print("two-seat vs centralized param diff:", "%.3e" % eq["max_param_diff_two_seat_vs_central"])
    print("holdout max abs err (two-seat vs centralized):",
          "%.6f kW" % eq["holdout_max_abs_err_two_seat_vs_central_kw"],
          "(target < %.3f)" % eq["target_kw"],
          "->", "OK" if eq["within_target"] else "FAIL")
    print("  (info) centralized 3-step vs converged fit:",
          "%.4f kW" % eq["holdout_max_abs_err_central_vs_converged_kw"])
    print("\nlabel counts:")
    for group, counts in report["label_counts"].items():
        print("  %-16s %s" % (group, counts))
    cap = report["cap_temperature"]
    print("\ncap-vs-temperature sample:")
    edge = cap["edge"]
    print("  change index:", cap["change_index"], "of", cap["batch_size"],
          "(after halfway:", cap["change_after_half_batch"], ")")
    print("  upper-limit edge: pre %.4f kW -> post %.4f kW" %
          (edge["pre_change_edge_kw"], edge["post_change_edge_kw"]))
    print("  inferences above their upper limit:", cap["above_edge"]["count"],
          cap["above_edge"]["causes"])
    print("  inferences below their upper limit:", cap["below_edge"]["count"],
          cap["below_edge"]["causes"])
    print("  published energy (evidence-aware): %.4f kW-samples" % cap["published_energy_aware_kw"])
    print("  published energy (naive observed): %.4f kW-samples" % cap["published_energy_naive_kw"])
    print("  recovered headroom: %.4f kW-samples" % cap["recovered_headroom_kw"])

    dv = report.get("dispatch_verification")
    if dv is not None:
        print("\n" + render_board(dv))

    vt = report.get("verification_throughput")
    if vt is not None:
        print("\n批量核查性能（%d 核，%d 时段）: %.3f s（红线 <= %.2f s）-> %s"
              % (vt["workers"], vt["periods_checked"], vt["elapsed_s"],
                 vt["limit_s"], "OK" if vt["meets_performance_line"] else "FAIL"))
        print("  throughput: %.0f periods/s" % vt["periods_per_sec"])

    if "throughput" in report:
        t = report["throughput"]
        print("\nthroughput (2 cores): %.0f valid points/s (target >= %d) -> %s"
              % (t["points_per_sec"], t["target"], "OK" if t["meets_target"] else "FAIL"))


if __name__ == "__main__":
    sys.exit(main())
