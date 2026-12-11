"""The 48 sealed review samples and the 800k-period batch performance load.

The sealed package is a fixed, deterministic 校验包 (sealed acceptance pack):
exactly 48 flat-top event 件号, deliberately mixing

* ``dispatch_confirmed``      -- a covering dispatch notice whose limit is the
                                binding ceiling below the equipment rating, with
                                a real unclipped deficit -> compensation eligible;
* ``natural_rated``          -- no notice; the flat top sits on the inverter's
                                own rated upper limit (natural saturation);
* ``natural_cloud``          -- no notice; a cloud shadow flattened irradiance
                                and power follows the unclipped surface;
* ``pending_*``              -- a notice exists but the evidence does not close
                                (coverage / limit mismatch / no model deficit /
                                station mismatch) -> 待查.

The no-notice natural windows are the samples that must NEVER be routed through
the curtailment compensation channel.
"""

import multiprocessing as mp
import time

from . import data
from .dispatch import build_unclipped_model

SEALED_COUNT = 48
SEALED_SEED = 20261211
SEALED_INTERVAL_MINUTES = 5

BULK_PERIOD_COUNT = 800_000
BULK_CASE_COUNT = 1600
BULK_WORKERS = 4
BULK_LIMIT_S = 1.4

# Scenario plan: 20 confirmed dispatch, 12 equipment-rated natural saturation,
# 10 cloud-shadow natural plateaus, 6 notice-but-pending evidence cases.
_PLAN = (
    ["dispatch_confirmed"] * 20
    + ["natural_rated"] * 12
    + ["natural_cloud"] * 10
    + ["pending_coverage"] * 2
    + ["pending_limit_mismatch"] * 2
    + ["pending_no_headroom"] * 1
    + ["pending_station_mismatch"] * 1
)

_EXPECTED_VERDICT = {
    "dispatch_confirmed": ("dispatch_curtailment", True),
    "natural_rated": ("natural_saturation", False),
    "natural_cloud": ("natural_plateau", False),
    "pending_coverage": ("pending_review", False),
    "pending_limit_mismatch": ("pending_review", False),
    "pending_no_headroom": ("pending_review", False),
    "pending_station_mismatch": ("pending_review", False),
}


def _clean(irr, temp):
    return data._clean_power(irr, temp)


def _base_conditions(rng, irr_lo, irr_hi, temp_lo, temp_hi):
    return rng.uniform(irr_lo, irr_hi), rng.uniform(temp_lo, temp_hi)


def _periods_pinned(rng, n, irr0, temp0, ceiling, noise_sd=0.004):
    """Window whose output is pinned at ``ceiling`` (dispatch or rated)."""
    periods = []
    for k in range(n):
        irr = irr0 + rng.gauss() * 8.0
        temp = temp0 + rng.gauss() * 0.8
        clean = _clean(irr, temp)
        observed = min(clean, ceiling) + rng.gauss() * noise_sd
        periods.append({
            "index": k,
            "irradiance_wm2": irr,
            "temperature_c": temp,
            "observed_power_kw": observed,
        })
    return periods


def _periods_flat_sky(rng, n, irr_level, temp0, irr_noise=0.4, temp_noise=0.3):
    """Cloud-shadow window: irradiance holds at a low flat level."""
    periods = []
    for k in range(n):
        irr = irr_level + rng.gauss() * irr_noise
        temp = temp0 + rng.gauss() * temp_noise
        periods.append({
            "index": k,
            "irradiance_wm2": irr,
            "temperature_c": temp,
            "observed_power_kw": _clean(irr, temp),
        })
    return periods


def _make_case(rng, seq, scenario):
    case_id = "SEAL-%03d" % (seq + 1)
    station_id = "ST-SEAL-%02d" % ((seq % 16) + 1)
    device_id = "INV-%s-A" % station_id.split("-")[-1]
    n = rng.randint(40, 64)
    interval = SEALED_INTERVAL_MINUTES
    notice = None
    rated = rng.uniform(5.6, 8.0)

    if scenario == "dispatch_confirmed":
        irr0, temp0 = _base_conditions(rng, 880.0, 1060.0, 28.0, 42.0)
        clean0 = _clean(irr0, temp0)
        limit = clean0 * rng.uniform(0.62, 0.80)
        # Dispatch limit is unambiguously the binding ceiling below the rating.
        rated = max(rated, limit + rng.uniform(0.5, 1.4))
        periods = _periods_pinned(rng, n, irr0, temp0, limit)
        notice = {
            "notice_id": "DISP-NOT-%04d" % (seq + 1),
            "station_id": station_id,
            "limit_kw": limit,
            "coverage_start": 0,
            "coverage_end": n - 1,
            "issued": True,
            "source": "dispatch_notice",
        }

    elif scenario == "natural_rated":
        irr0, temp0 = _base_conditions(rng, 950.0, 1080.0, 26.0, 44.0)
        clean0 = _clean(irr0, temp0)
        # Nameplate rating is the binding ceiling and the sky exceeds it.
        rated = min(rng.uniform(3.9, 4.7), clean0 - 0.35)
        rated = max(rated, 3.4)
        periods = _periods_pinned(rng, n, irr0, temp0, rated)

    elif scenario == "natural_cloud":
        high = rng.uniform(820.0, 1000.0)
        shadow = high * rng.uniform(0.45, 0.62)
        temp0 = rng.uniform(18.0, 34.0)
        rated = rng.uniform(6.0, 8.5)
        periods = _periods_flat_sky(rng, n, shadow, temp0)

    elif scenario == "pending_coverage":
        irr0, temp0 = _base_conditions(rng, 900.0, 1050.0, 28.0, 42.0)
        clean0 = _clean(irr0, temp0)
        limit = clean0 * rng.uniform(0.65, 0.80)
        rated = max(rated, limit + 0.8)
        periods = _periods_pinned(rng, n, irr0, temp0, limit)
        notice = {
            "notice_id": "DISP-NOT-%04d" % (seq + 1),
            "station_id": station_id,
            "limit_kw": limit,
            "coverage_start": 0,
            "coverage_end": max(1, n // 2),  # notice ends halfway: gap
            "issued": True,
            "source": "dispatch_notice",
        }

    elif scenario == "pending_limit_mismatch":
        # Output is pinned at the equipment rating, but a notice quotes a
        # limit that does not track the observed plateau.
        irr0, temp0 = _base_conditions(rng, 950.0, 1080.0, 28.0, 44.0)
        clean0 = _clean(irr0, temp0)
        rated = min(rng.uniform(3.9, 4.6), clean0 - 0.35)
        rated = max(rated, 3.4)
        periods = _periods_pinned(rng, n, irr0, temp0, rated)
        if rng.randint(0, 1) == 0:
            notice_limit = rated * rng.uniform(1.18, 1.35)  # notice looser
        else:
            notice_limit = rated * rng.uniform(0.70, 0.85)  # notice tighter
        notice = {
            "notice_id": "DISP-NOT-%04d" % (seq + 1),
            "station_id": station_id,
            "limit_kw": notice_limit,
            "coverage_start": 0,
            "coverage_end": n - 1,
            "issued": True,
            "source": "dispatch_notice",
        }

    elif scenario == "pending_no_headroom":
        # Flat low-irradiance sky whose level coincidentally equals the notice
        # limit; the unclipped model sees no material deficit.
        shadow = rng.uniform(470.0, 640.0)
        temp0 = rng.uniform(18.0, 30.0)
        periods = _periods_flat_sky(rng, n, shadow, temp0)
        plateau = _clean(shadow, temp0)
        rated = rng.uniform(6.0, 8.5)
        notice = {
            "notice_id": "DISP-NOT-%04d" % (seq + 1),
            "station_id": station_id,
            "limit_kw": plateau,
            "coverage_start": 0,
            "coverage_end": n - 1,
            "issued": True,
            "source": "dispatch_notice",
        }

    elif scenario == "pending_station_mismatch":
        irr0, temp0 = _base_conditions(rng, 900.0, 1050.0, 28.0, 42.0)
        clean0 = _clean(irr0, temp0)
        limit = clean0 * rng.uniform(0.65, 0.80)
        rated = max(rated, limit + 0.8)
        periods = _periods_pinned(rng, n, irr0, temp0, limit)
        notice = {
            "notice_id": "DISP-NOT-%04d" % (seq + 1),
            "station_id": "ST-OTHER-99",  # notice belongs to another plant
            "limit_kw": limit,
            "coverage_start": 0,
            "coverage_end": n - 1,
            "issued": True,
            "source": "dispatch_notice",
        }

    else:  # pragma: no cover - plan is exhaustive
        raise ValueError("unknown sealed scenario %r" % scenario)

    return {
        "case_id": case_id,
        "device_id": device_id,
        "station_id": station_id,
        "scenario": scenario,
        "interval_minutes": interval,
        "rated_capacity_kw": round(float(rated), 6),
        "notice": notice,
        "periods": periods,
    }


def build_sealed_package(count=SEALED_COUNT, seed=SEALED_SEED):
    """Build the deterministic 48-sample sealed validation pack."""
    if count != SEALED_COUNT:
        raise ValueError("the sealed pack contains exactly %d samples" % SEALED_COUNT)
    rng = data.Lcg(seed)
    plan = list(_PLAN)
    # Mix the scenarios so notified and natural windows alternate in the batch.
    for i in range(len(plan) - 1, 0, -1):
        j = rng.randint(0, i)
        plan[i], plan[j] = plan[j], plan[i]

    cases = [_make_case(rng, seq, scenario) for seq, scenario in enumerate(plan)]
    expected = {}
    for case, scenario in zip(cases, plan):
        verdict, eligible = _EXPECTED_VERDICT[scenario]
        expected[case["case_id"]] = {
            "scenario": scenario,
            "verdict": verdict,
            "eligible": eligible,
            "has_notice": case["notice"] is not None,
        }

    no_notice = [c["case_id"] for c in cases if c["notice"] is None]
    return {
        "package": "dispatch-event-sealed-pack",
        "version": 1,
        "count": len(cases),
        "seed": seed,
        "interval_minutes": SEALED_INTERVAL_MINUTES,
        "rule": ("no-notice natural plateaus (rated saturation / cloud shadow) "
                "must never enter the dispatch-curtailment compensation channel"),
        "no_notice_case_ids": no_notice,
        "manifest": {"expected": expected},
        "cases": cases,
    }


def export_sealed_package(path, seed=SEALED_SEED):
    import json
    package = build_sealed_package(seed=seed)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(package, fh, indent=1, ensure_ascii=False)
        fh.write("\n")
    return path


def load_sealed_package(path):
    import json
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------------------
# 800k-period / 4-core batch performance check (compact numeric kernel).
# ---------------------------------------------------------------------------

def make_bulk_rows(n_periods=BULK_PERIOD_COUNT, n_cases=BULK_CASE_COUNT,
                   seed=SEALED_SEED + 101):
    """Compact period tuples ``(case_index, period_index, irr, temp, obs, dt)``.

    Cases are laid out contiguously so the row list splits into case-aligned
    shards. Scenarios mirror the sealed mix (dispatch pin / rated saturation /
    cloud flat) at scale.
    """
    if n_periods % n_cases != 0:
        raise ValueError("n_periods must be divisible by n_cases")
    per_case = n_periods // n_cases
    rng = data.Lcg(seed)
    dt = SEALED_INTERVAL_MINUTES / 60.0
    rows = []
    for ci in range(n_cases):
        kind = rng.randint(0, 9)
        irr0 = 820.0 + rng.uniform(0.0, 260.0)
        temp0 = 18.0 + rng.uniform(0.0, 28.0)
        clean0 = data._clean_power(irr0, temp0)
        if kind < 5:  # dispatch-pinned-like
            ceiling = clean0 * rng.uniform(0.62, 0.82)
        elif kind < 8:  # equipment rated saturation
            ceiling = min(rng.uniform(3.9, 4.7), clean0 - 0.3)
        else:  # cloud shadow: output follows the sky, no ceiling
            ceiling = None
        for pi in range(per_case):
            irr = irr0 + (rng.uniform(0.0, 1.0) - 0.5) * 20.0
            temp = temp0 + (rng.uniform(0.0, 1.0) - 0.5) * 2.0
            clean = data._clean_power(irr, temp)
            obs = clean if ceiling is None else min(clean, ceiling)
            rows.append((ci, pi, irr, temp, obs, dt))
    return rows


def _bulk_shard(args):
    """Worker: score one shard with the unclipped model and reduce per case."""
    weights, rows = args
    w0, w1, w2, w3, w4, w5 = weights
    n_cases = max((r[0] for r in rows), default=-1) + 1
    # per-case accumulators: count, sum_obs, min_obs, max_obs, sum_pred, sum_e
    acc = [[0, 0.0, float("inf"), -float("inf"), 0.0, 0.0]
           for _ in range(n_cases)]
    checked = 0
    for ci, _pi, irr, temp, obs, dt in rows:
        ir = irr / 1000.0
        dtx = (temp - 25.0) / 10.0
        pred = (w0 + w1 * ir + w2 * dtx + w3 * ir * dtx
                + w4 * ir * ir + w5 * dtx * dtx)
        deficit = pred - obs
        energy = deficit * dt if deficit > 0.0 else 0.0
        st = acc[ci]
        st[0] += 1
        st[1] += obs
        if obs < st[2]:
            st[2] = obs
        if obs > st[3]:
            st[3] = obs
        st[4] += pred
        st[5] += energy
        checked += 1
    return checked, acc


def run_verification_benchmark(n_periods=BULK_PERIOD_COUNT,
                               workers=BULK_WORKERS,
                               limit_s=BULK_LIMIT_S,
                               model=None, clock=None, rows=None):
    """Time the batch check of ``n_periods`` slots on ``workers`` cores.

    Load construction and model fitting happen before the clock starts (same
    convention as ``benchmark.run_benchmark``); the timed region covers pool
    launch, shard inference and per-case reduction.
    """
    clock = clock or time.perf_counter
    model = model or build_unclipped_model()
    weights = tuple(model.weights)
    if rows is None:
        rows = make_bulk_rows(n_periods)
    n_cases = len({r[0] for r in rows})

    # Case-aligned contiguous shards (each shard is a block of whole cases).
    per_case = len(rows) // n_cases
    boundaries = [0]
    for w in range(1, workers):
        case_cut = (n_cases * w) // workers
        boundaries.append(case_cut * per_case)
    boundaries.append(len(rows))
    chunks = [rows[boundaries[w]:boundaries[w + 1]] for w in range(workers)]

    t0 = clock()
    if workers == 1:
        parts = [_bulk_shard((weights, chunks[0]))]
    else:
        ctx = mp.get_context("fork")
        with ctx.Pool(workers) as pool:
            parts = pool.map(_bulk_shard, [(weights, chunk) for chunk in chunks])
    elapsed = clock() - t0

    checked = sum(p[0] for p in parts)
    energy_total = 0.0
    case_stats = {}
    for _checked, acc in parts:
        for ci, st in enumerate(acc):
            if st[0] == 0:
                continue
            if ci in case_stats:
                prev = case_stats[ci]
                prev[0] += st[0]
                prev[1] += st[1]
                prev[2] = min(prev[2], st[2])
                prev[3] = max(prev[3], st[3])
                prev[4] += st[4]
                prev[5] += st[5]
            else:
                case_stats[ci] = list(st)
    energy_total = sum(st[5] for st in case_stats.values())
    rate = checked / elapsed if elapsed > 0 else float("inf")
    return {
        "periods_target": n_periods,
        "periods_checked": checked,
        "cases": len(case_stats),
        "workers": workers,
        "elapsed_s": elapsed,
        "limit_s": limit_s,
        "periods_per_sec": rate,
        "total_deficit_energy_kwh": energy_total,
        "meets_performance_line": checked == n_periods and elapsed <= limit_s,
    }


def run_acceptance_gate(model=None):
    """One-command acceptance for the whole dispatch-verification feature.

    Runs the 48 sealed samples (adjudication key, no-notice block, mixed-batch
    vs single-station 0.03 kWh line, shuffle invariance and exact reverse
    formula reconciliation) plus the 4-core / 800k-period performance line.
    """
    from .dispatch import verification_summary, verify_sealed_package
    model = model or build_unclipped_model()
    package = build_sealed_package()
    verification = verify_sealed_package(model, package)
    summary = verification_summary(verification)
    perf = run_verification_benchmark(model=model)

    c = summary["criteria"]
    checks = {
        "sealed_pack_has_48_samples": c["sealed_count_is_48"],
        "sealed_adjudication_key_matches": c["sealed_key_matches"],
        "no_notice_natural_plateaus_blocked": c["no_notice_natural_blocked"],
        "mixed_batch_vs_single_station_within_0_03_kwh":
            c["batch_vs_single_within_0_03_kwh"],
        "shuffled_station_order_within_0_03_kwh":
            c["all_shuffles_within_0_03_kwh"],
        "eligible_case_ids_reverse_formula_exact":
            c["eligible_list_reverse_recompute_exact"],
        "eligible_sets_stable_under_shuffle":
            c["eligible_sets_stable_under_shuffle"],
        "batch_check_800k_periods_4cores_within_1_4s":
            perf["meets_performance_line"],
    }
    return {
        "all_pass": all(checks.values()),
        "checks": checks,
        "eligible_case_ids": summary["eligible_case_ids"],
        "eligible_count": summary["eligible_count"],
        "total_claimable_energy_kwh": summary["total_claimable_energy_kwh"],
        "batch_vs_single_max_diff_kwh":
            summary["batch_vs_single_max_diff_kwh"],
        "reverse_reconcile": summary["reverse_reconcile"],
        "performance": perf,
    }


def render_acceptance_gate(gate):
    lines = ["限发事件核查 · 验收闸门", "=" * 72]
    for name, ok in gate["checks"].items():
        lines.append("  [%s] %s" % ("PASS" if ok else "FAIL", name))
    p = gate["performance"]
    lines.append("  [INFO] 800k 时段 / %d 核耗时 %.3f s（红线 %.2f s），"
                 "吞吐 %.0f 时段/s" % (
                     p["workers"], p["elapsed_s"], p["limit_s"],
                     p["periods_per_sec"]))
    lines.append("  [INFO] 够格申领件号 %d 件：%s" % (
        gate["eligible_count"], ", ".join(gate["eligible_case_ids"])))
    lines.append("  [INFO] 补偿电量合计 %.4f kWh；批次/单站最大差 %.3e kWh"
                 % (gate["total_claimable_energy_kwh"],
                    gate["batch_vs_single_max_diff_kwh"]))
    lines.append("=" * 72)
    lines.append("ACCEPTANCE: %s" % ("PASS" if gate["all_pass"] else "FAIL"))
    return "\n".join(lines)
