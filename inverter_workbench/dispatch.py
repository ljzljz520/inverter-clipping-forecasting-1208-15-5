"""Dispatch-curtailment event verification (限发事件核查).

The workbench already learns the *unclipped* power surface from sensor data.
This module turns that model into a claim-review desk:

* A ``Case`` is one abnormal flat-top event (one 件号) on one station, with its
  time-ordered periods, an optional dispatch notice (调度通知) and the
  equipment rated upper limit (设备额定上限) snapshot.
* ``verify_cases`` pushes *all* windows in one mixed batch -- notified dispatch
  windows together with natural saturated / cloud-shadow windows -- through the
  same stateless unclipped model and regroups the per-period difference ledger
  per case. Reordering stations or cases cannot change a case's result because
  every prediction is independent and each ledger is summed in the window's
  own time order.
* ``review_case`` is the single-station inference reference. The mixed-batch
  energy for every case matches it to floating-point rounding (acceptance
  line: <= 0.03 kWh).
* Adjudication is evidence based: a case is ``dispatch_curtailment`` and enters
  the compensation channel only when a covering notice tracks the observed
  plateau, the dispatch limit (not the equipment rating) is the binding
  ceiling, and the unclipped model shows a real deficit. Everything with a
  notice but contradictory/missing evidence becomes ``pending_review`` (待查).
  A flat top with no notice -- including natural inverter-rated saturation and
  cloud shadows -- is always blocked from the compensation channel.

The claim energy is the canonical difference formula (kWh)::

    E_claim = dt_hours * sum_t max(0, P_unclipped(t) - P_observed(t))

``reverse_recompute`` rebuilds the eligible 件号 list from the per-period
difference ledger with that formula alone; the two lists must match exactly.
"""

from .features import features_from_sensors
from .model import fit_least_squares
from . import data

# Evidence tolerances. Powers are kW; the 0.03 kW figure mirrors the
# workbench's flatness tolerance and the energy acceptance line is 0.03 kWh.
PLATEAU_TRACK_TOL_KW = 0.05
RATED_BIND_TOL_KW = 0.05
MIN_NOTICE_COVERAGE_RATIO = 0.8
MIN_MEAN_DEFICIT_KW = 0.03
BATCH_VS_SINGLE_ENERGY_TOL_KWH = 0.03

DEFAULT_INTERVAL_MINUTES = 5

VERDICT_DISPATCH = "dispatch_curtailment"
VERDICT_PENDING = "pending_review"
VERDICT_NATURAL_SATURATION = "natural_saturation"
VERDICT_NATURAL_PLATEAU = "natural_plateau"

CHANNEL_COMPENSATION = "compensation_claim"
CHANNEL_REVIEW_QUEUE = "review_queue"
CHANNEL_BLOCKED = "blocked"

CLAIM_FORMULA = (
    "E_claim_kwh = dt_hours * sum_t max(0, P_unclipped_kw(t) - P_observed_kw(t))"
)


def build_unclipped_model(dataset=None):
    """Converged least-squares unclipped-power model used for claim estimates.

    The fit pool is exactly the saturated sample pool (both causes) from the
    workbench dataset; ``clean_power_kw`` is the sensor-only sky surface, so
    the fitted model is the "未限发功率模型" the desk uses.
    """
    dataset = dataset or data.build_dataset()
    train = data.flatten(dataset["curtailment"]) + data.flatten(dataset["natural_plateau"])
    return fit_least_squares(train)


def interval_hours(case):
    return float(case.get("interval_minutes", DEFAULT_INTERVAL_MINUTES)) / 60.0


def difference_deficit_kw(predicted_kw, observed_kw):
    """Per-period curtailment deficit (kW): only power the sky would have
    allowed above the measured output counts."""
    d = predicted_kw - observed_kw
    return d if d > 0.0 else 0.0


def contribution_kwh(predicted_kw, observed_kw, dt_hours):
    """One period's contribution to the claim energy (kWh)."""
    return difference_deficit_kw(predicted_kw, observed_kw) * dt_hours


def _predict(model, period):
    # Identical arithmetic to LinearPowerModel.predict_sensors so the mixed
    # batch and the single-station path produce bit-identical predictions.
    return model.predict_features(
        features_from_sensors(period["irradiance_wm2"], period["temperature_c"])
    )


def median(values):
    ordered = sorted(values)
    n = len(ordered)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def compute_case_ledger(case, model):
    """Single-station reference: ordered per-period difference ledger."""
    dt = interval_hours(case)
    rows = []
    total = 0.0
    for index, period in enumerate(case["periods"]):
        pred = _predict(model, period)
        observed = float(period["observed_power_kw"])
        deficit = difference_deficit_kw(pred, observed)
        energy = deficit * dt
        rows.append({
            "index": index,
            "pred_kw": pred,
            "observed_kw": observed,
            "deficit_kw": deficit,
            "energy_kwh": energy,
        })
        total += energy
    return {
        "case_id": case["case_id"],
        "station_id": case.get("station_id"),
        "dt_hours": dt,
        "interval_minutes": case.get("interval_minutes", DEFAULT_INTERVAL_MINUTES),
        "rows": rows,
        "energy_kwh": total,
    }


def _empty_ledger(case):
    return {
        "case_id": case["case_id"],
        "station_id": case.get("station_id"),
        "dt_hours": interval_hours(case),
        "interval_minutes": case.get("interval_minutes", DEFAULT_INTERVAL_MINUTES),
        "rows": [],
        "energy_kwh": 0.0,
    }


def _notice_coverage_ratio(notice, n):
    start = int(notice.get("coverage_start", 0))
    end = int(notice.get("coverage_end", n - 1))
    lo = max(0, start)
    hi = min(n - 1, end)
    covered = (hi - lo + 1) if hi >= lo else 0
    return (covered / float(n)) if n else 0.0


def adjudicate(case, ledger):
    """Apply the evidence rules and return the review result for one case."""
    rows = ledger["rows"]
    n = len(rows)
    dt = ledger["dt_hours"]
    observed = [r["observed_kw"] for r in rows]
    predicted = [r["pred_kw"] for r in rows]

    plateau = median(observed)
    flatness = (max(observed) - min(observed)) if observed else 0.0
    mean_observed = sum(observed) / n if n else 0.0
    mean_pred = sum(predicted) / n if n else 0.0
    mean_deficit = sum(r["deficit_kw"] for r in rows) / n if n else 0.0
    energy = ledger["energy_kwh"]

    rated = case.get("rated_capacity_kw")
    notice = case.get("notice")
    flags = []

    evidence = {
        "period_count": n,
        "dt_hours": dt,
        "notice_id": notice.get("notice_id") if notice else None,
        "notice_limit_kw": float(notice["limit_kw"]) if notice else None,
        "notice_coverage_ratio": (
            _notice_coverage_ratio(notice, n) if notice else None
        ),
        "rated_capacity_kw": rated,
        "observed_plateau_kw": plateau,
        "observed_flatness_kw": flatness,
        "mean_observed_kw": mean_observed,
        "mean_unclipped_pred_kw": mean_pred,
        "mean_deficit_kw": mean_deficit,
        "observed_minus_notice_kw": (
            plateau - float(notice["limit_kw"]) if notice else None
        ),
        "observed_minus_rated_kw": (
            plateau - float(rated) if rated is not None else None
        ),
        "model_minus_plateau_kw": mean_pred - plateau,
        "deficit_energy_kwh": energy,
        "flags": flags,
    }

    base = {
        "case_id": case["case_id"],
        "device_id": case.get("device_id"),
        "station_id": case.get("station_id"),
        "scenario": case.get("scenario"),
        "evidence": evidence,
    }

    # ---- No dispatch notice at all: the compensation channel is closed. ----
    if notice is None:
        rated_saturates = (
            rated is not None
            and abs(plateau - float(rated)) <= RATED_BIND_TOL_KW
            and mean_pred > float(rated) + PLATEAU_TRACK_TOL_KW
        )
        if rated_saturates:
            verdict = VERDICT_NATURAL_SATURATION
            reason = (
                "平顶贴设备额定上限 %.3f kW，未下发调度通知：设备自身额定饱和，"
                "不是调度限发" % float(rated)
            )
            evidence["cause_reason"] = reason
            return {
                **base,
                "verdict": verdict,
                "channel": CHANNEL_BLOCKED,
                "eligible_for_claim": False,
                "claimable_energy_kwh": 0.0,
                "provisional_energy_kwh": energy,
            }
        verdict = VERDICT_NATURAL_PLATEAU
        reason = (
            "窗口无调度通知，平顶与未限发模型/低辐照自然工况一致：自然平顶，"
            "坚决不走限发补偿通道"
        )
        evidence["cause_reason"] = reason
        return {
            **base,
            "verdict": verdict,
            "channel": CHANNEL_BLOCKED,
            "eligible_for_claim": False,
            "claimable_energy_kwh": 0.0,
            "provisional_energy_kwh": energy,
        }

    # ---- A notice exists: every evidence gate must agree. ------------------
    if notice.get("station_id") and case.get("station_id") and \
            notice["station_id"] != case["station_id"]:
        flags.append("notice_station_mismatch")

    coverage = _notice_coverage_ratio(notice, n)
    evidence["notice_coverage_ratio"] = coverage
    if coverage < MIN_NOTICE_COVERAGE_RATIO:
        flags.append("notice_window_coverage_below_%.0f%%"
                     % (MIN_NOTICE_COVERAGE_RATIO * 100))

    limit = float(notice["limit_kw"])
    tracks_notice = abs(plateau - limit) <= PLATEAU_TRACK_TOL_KW
    if not tracks_notice:
        flags.append("plateau_not_tracking_notice_limit")

    if rated is not None and limit > float(rated) + RATED_BIND_TOL_KW:
        flags.append("notice_limit_above_equipment_rated")

    plateau_tracks_rated = (
        rated is not None and abs(plateau - float(rated)) <= RATED_BIND_TOL_KW
    )
    if plateau_tracks_rated and not (tracks_notice and
                                      abs(limit - float(rated)) <= RATED_BIND_TOL_KW):
        flags.append("plateau_tracks_equipment_rated_not_notice")

    model_shows_deficit = mean_deficit >= MIN_MEAN_DEFICIT_KW and \
        mean_pred > limit + PLATEAU_TRACK_TOL_KW
    if not model_shows_deficit:
        flags.append("unclipped_model_shows_no_material_deficit")

    dispatch_confirmed = not flags and tracks_notice and model_shows_deficit

    if dispatch_confirmed:
        reason = (
            "调度通知 %s 覆盖整个平顶窗口（覆盖 %.0f%%），实测平顶 %.3f kW 与"
            "通知限发值 %.3f kW 吻合，且该上限低于设备额定 %.3f kW；未限发模型"
            "估算均值 %.3f kW，差额公式电量 %.4f kWh，证据链闭合，判调度限发"
            % (notice.get("notice_id"), coverage * 100, plateau, limit,
               rated if rated is not None else float("nan"), mean_pred, energy)
        )
        evidence["cause_reason"] = reason
        return {
            **base,
            "verdict": VERDICT_DISPATCH,
            "channel": CHANNEL_COMPENSATION,
            "eligible_for_claim": True,
            "claimable_energy_kwh": energy,
            "provisional_energy_kwh": energy,
        }

    reason = (
        "存在调度通知 %s 但证据未闭合（%s）：先标待查，不进入补偿申领，"
        "差额公式参考电量 %.4f kWh 留档"
        % (notice.get("notice_id"), ", ".join(flags) or "证据不足", energy)
    )
    evidence["cause_reason"] = reason
    return {
        **base,
        "verdict": VERDICT_PENDING,
        "channel": CHANNEL_REVIEW_QUEUE,
        "eligible_for_claim": False,
        "claimable_energy_kwh": 0.0,
        "provisional_energy_kwh": energy,
    }


def review_case(case, model):
    """Single-station inference + adjudication reference for one 件号."""
    return adjudicate(case, compute_case_ledger(case, model))


def verify_cases(cases, model):
    """Run one mixed batch over all windows and verify every case.

    Notified dispatch windows and natural (rated-saturation / cloud-shadow)
    windows are flattened into a single inference pass. The model is stateless
    and every period is scored independently; rows are regrouped per case in
    the case's canonical time order. Returns results, ledgers and the eligible
    件号 list in the input case order.
    """
    cases = list(cases)
    ledgers = [_empty_ledger(case) for case in cases]

    # One flat mixed batch: (case position, local period index, period).
    flat = []
    for ci, case in enumerate(cases):
        for index, period in enumerate(case["periods"]):
            flat.append((ci, index, period))

    for ci, index, period in flat:
        ledger = ledgers[ci]
        pred = _predict(model, period)
        observed = float(period["observed_power_kw"])
        deficit = difference_deficit_kw(pred, observed)
        energy = deficit * ledger["dt_hours"]
        ledger["rows"].append({
            "index": index,
            "pred_kw": pred,
            "observed_kw": observed,
            "deficit_kw": deficit,
            "energy_kwh": energy,
        })
        ledger["energy_kwh"] += energy

    results = [adjudicate(case, ledger) for case, ledger in zip(cases, ledgers)]
    eligible = [r["case_id"] for r in results if r["eligible_for_claim"]]
    counts = {}
    for r in results:
        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
    total_claim = sum(r["claimable_energy_kwh"] for r in results)

    return {
        "claim_formula": CLAIM_FORMULA,
        "case_order": [c["case_id"] for c in cases],
        "results": results,
        "ledgers": ledgers,
        "verdict_counts": counts,
        "eligible_case_ids": eligible,
        "eligible_count": len(eligible),
        "total_claimable_energy_kwh": total_claim,
    }


def claim_is_eligible(verdict, energy_kwh):
    """The eligibility rule as a pure function of verdict and formula energy."""
    return verdict == VERDICT_DISPATCH and energy_kwh > 0.0


def reverse_recompute(report):
    """Reverse-check the eligible 件号 list using only the difference ledger.

    Rebuilds every case's claim energy from raw (pred, observed) rows via the
    canonical formula and reapplies the eligibility rule. The recomputed list
    must be exactly the batch's reported eligible list (same ids, same order).
    """
    recomputed_ids = []
    energy_diffs = []
    for result, ledger in zip(report["results"], report["ledgers"]):
        energy = 0.0
        for row in ledger["rows"]:
            energy += row["deficit_kw"] * ledger["dt_hours"]
        energy_diffs.append(abs(energy - result["provisional_energy_kwh"]))
        if claim_is_eligible(result["verdict"], energy):
            recomputed_ids.append(result["case_id"])

    reported_ids = list(report["eligible_case_ids"])
    return {
        "formula": CLAIM_FORMULA,
        "eligible_case_ids_recomputed": recomputed_ids,
        "eligible_case_ids_reported": reported_ids,
        "eligible_list_exact": recomputed_ids == reported_ids,
        "eligible_set_exact": set(recomputed_ids) == set(reported_ids),
        "energy_max_abs_diff_kwh": max(energy_diffs) if energy_diffs else 0.0,
        "exact": recomputed_ids == reported_ids
        and (max(energy_diffs) if energy_diffs else 0.0) == 0.0,
    }


def shuffled_cases(cases, seed):
    """Deterministic Fisher-Yates reordering of station/event ordering."""
    rng = data.Lcg(seed)
    out = list(cases)
    for i in range(len(out) - 1, 0, -1):
        j = rng.randint(0, i)
        out[i], out[j] = out[j], out[i]
    return out


def energy_by_case_id(report):
    return {r["case_id"]: r["provisional_energy_kwh"] for r in report["results"]}


def check_order_invariance(cases, model, shuffle_seeds=(101, 202, 303)):
    """Mixed batch vs per-station inference, including reordered station runs.

    Returns the single-station maximum gap and one record per shuffle run.
    """
    batch = verify_cases(cases, model)
    single = {c["case_id"]: review_case(c, model) for c in cases}
    single_gap = 0.0
    for result in batch["results"]:
        gap = abs(result["provisional_energy_kwh"]
                  - single[result["case_id"]]["provisional_energy_kwh"])
        if gap > single_gap:
            single_gap = gap

    shuffle_runs = []
    base_energy = energy_by_case_id(batch)
    base_eligible = set(batch["eligible_case_ids"])
    for seed in shuffle_seeds:
        reordered = shuffled_cases(cases, seed)
        shuffled_report = verify_cases(reordered, model)
        shuffled_energy = energy_by_case_id(shuffled_report)
        max_gap = max(abs(shuffled_energy[cid] - base_energy[cid])
                      for cid in base_energy)
        shuffled_eligible = set(shuffled_report["eligible_case_ids"])
        shuffle_runs.append({
            "shuffle_seed": seed,
            "max_energy_diff_vs_original_kwh": max_gap,
            "max_energy_diff_vs_single_kwh": max(
                abs(shuffled_energy[cid]
                    - single[cid]["provisional_energy_kwh"])
                for cid in shuffled_energy),
            "eligible_set_identical": shuffled_eligible == base_eligible,
            "within_0_03_kwh": max_gap <= BATCH_VS_SINGLE_ENERGY_TOL_KWH,
        })

    reconcile = reverse_recompute(batch)
    return {
        "single_station_max_energy_diff_kwh": single_gap,
        "batch_vs_single_within_0_03_kwh":
            single_gap <= BATCH_VS_SINGLE_ENERGY_TOL_KWH,
        "shuffle_runs": shuffle_runs,
        "all_shuffles_within_tolerance":
            all(r["within_0_03_kwh"] for r in shuffle_runs),
        "all_shuffle_eligible_sets_exact":
            all(r["eligible_set_identical"] for r in shuffle_runs),
        "reverse_reconcile": reconcile,
    }


def verify_sealed_package(model, package=None, shuffle_seeds=(101, 202, 303)):
    """Run the full acceptance desk on the 48 sealed samples."""
    if package is None:
        from .sealed import build_sealed_package
        package = build_sealed_package()
    cases = package["cases"]
    report = verify_cases(cases, model)
    invariance = check_order_invariance(cases, model, shuffle_seeds)

    expected = package.get("manifest", {}).get("expected", {})
    key_mismatches = []
    for result in report["results"]:
        seal = expected.get(result["case_id"])
        if seal is None:
            continue
        if result["verdict"] != seal["verdict"] or \
                result["eligible_for_claim"] != seal["eligible"]:
            key_mismatches.append({
                "case_id": result["case_id"],
                "reported_verdict": result["verdict"],
                "sealed_verdict": seal["verdict"],
                "reported_eligible": result["eligible_for_claim"],
                "sealed_eligible": seal["eligible"],
            })

    no_notice_ids = [c["case_id"] for c in cases if c.get("notice") is None]
    no_notice_eligible = [
        cid for cid in no_notice_ids
        if next(r for r in report["results"] if r["case_id"] == cid)
        ["eligible_for_claim"]
    ]

    criteria = {
        "sealed_count_is_48": len(cases) == 48,
        "sealed_key_matches": not key_mismatches,
        "no_notice_natural_blocked": not no_notice_eligible,
        "batch_vs_single_within_0_03_kwh":
            invariance["batch_vs_single_within_0_03_kwh"],
        "all_shuffles_within_0_03_kwh":
            invariance["all_shuffles_within_tolerance"],
        "eligible_list_reverse_recompute_exact":
            invariance["reverse_reconcile"]["exact"],
        "eligible_sets_stable_under_shuffle":
            invariance["all_shuffle_eligible_sets_exact"],
    }
    return {
        "package_meta": {k: v for k, v in package.items() if k != "cases"},
        "report": report,
        "invariance": invariance,
        "sealed_key_mismatches": key_mismatches,
        "no_notice_case_ids": no_notice_ids,
        "no_notice_eligible_ids": no_notice_eligible,
        "criteria": criteria,
        "all_criteria_met": all(criteria.values()),
    }


def verification_summary(verification):
    """JSON/CLI-friendly view: results without the full period ledgers."""
    report = verification["report"]
    return {
        "claim_formula": report["claim_formula"],
        "sealed_count": verification["package_meta"].get("count"),
        "seed": verification["package_meta"].get("seed"),
        "verdict_counts": report["verdict_counts"],
        "eligible_case_ids": report["eligible_case_ids"],
        "eligible_count": report["eligible_count"],
        "total_claimable_energy_kwh": report["total_claimable_energy_kwh"],
        "batch_vs_single_max_diff_kwh":
            verification["invariance"]["single_station_max_energy_diff_kwh"],
        "shuffle_runs": verification["invariance"]["shuffle_runs"],
        "reverse_reconcile": verification["invariance"]["reverse_reconcile"],
        "sealed_key_mismatches": verification["sealed_key_mismatches"],
        "no_notice_case_count": len(verification["no_notice_case_ids"]),
        "no_notice_eligible_ids": verification["no_notice_eligible_ids"],
        "criteria": verification["criteria"],
        "all_criteria_met": verification["all_criteria_met"],
        "cases": report["results"],
    }


# ---------------------------------------------------------------------------
# Human-readable same-screen review board and drill-down curve.
# ---------------------------------------------------------------------------

def render_case_screen(result):
    ev = result["evidence"]
    lines = []
    lines.append("件号 %s   电站 %s   设备 %s" % (
        result["case_id"], result.get("station_id"), result.get("device_id")))
    lines.append("-" * 72)
    if ev["notice_id"]:
        lines.append("调度通知 : %s  限发上限 %.3f kW  窗口覆盖 %.0f%%" % (
            ev["notice_id"], ev["notice_limit_kw"],
            100.0 * (ev["notice_coverage_ratio"] or 0.0)))
    else:
        lines.append("调度通知 : （本窗口根本没有下发过通知）")
    rated = ev["rated_capacity_kw"]
    lines.append("设备额定 : %s kW" % ("%.3f" % rated if rated is not None else "未知"))
    lines.append("实际发电 : 平顶电平 %.3f kW  平坦度 %.4f kW  均值 %.3f kW" % (
        ev["observed_plateau_kw"], ev["observed_flatness_kw"],
        ev["mean_observed_kw"]))
    lines.append("未限发模型: 估算均值 %.3f kW  模型-平顶 %.3f kW  平均差额 %.4f kW" % (
        ev["mean_unclipped_pred_kw"], ev["model_minus_plateau_kw"],
        ev["mean_deficit_kw"]))
    if ev["observed_minus_notice_kw"] is not None:
        lines.append("同屏对照 : 实测-通知限发 %+.4f kW | 实测-额定 %+.4f kW" % (
            ev["observed_minus_notice_kw"],
            ev["observed_minus_rated_kw"] if ev["observed_minus_rated_kw"] is not None else 0.0))
    else:
        lines.append("同屏对照 : 实测-额定 %+.4f kW（无通知可对照）"
                     % (ev["observed_minus_rated_kw"] or 0.0))
    lines.append("差额公式 : %s" % CLAIM_FORMULA)
    lines.append("估算电量 : %.4f kWh（%d 个时段 × %.3f h）" % (
        ev["deficit_energy_kwh"], ev["period_count"], ev["dt_hours"]))
    verdict_cn = {
        VERDICT_DISPATCH: "判定：调度限发 -> 进入补偿申领通道（件号入册）",
        VERDICT_PENDING: "判定：证据未闭合 -> 先标待查（不发补偿）",
        VERDICT_NATURAL_SATURATION: "判定：设备额定自然饱和 -> 驳回补偿通道",
        VERDICT_NATURAL_PLATEAU: "判定：自然平顶（无通知）-> 驳回补偿通道",
    }[result["verdict"]]
    lines.append(verdict_cn)
    if ev["flags"]:
        lines.append("核查标记 : %s" % ", ".join(ev["flags"]))
    lines.append("依据     : %s" % ev["cause_reason"])
    return "\n".join(lines)


def ascii_curve(case, model, width=72, height=11):
    """Small terminal power-curve drill-down: observed vs unclipped model and
    the notice / rated ceilings as horizontal references."""
    ledger = compute_case_ledger(case, model)
    obs = [r["observed_kw"] for r in ledger["rows"]]
    pred = [r["pred_kw"] for r in ledger["rows"]]
    n = len(obs)
    refs = []
    notice = case.get("notice")
    if notice:
        refs.append((float(notice["limit_kw"]), "N"))
    if case.get("rated_capacity_kw") is not None:
        refs.append((float(case["rated_capacity_kw"]), "R"))

    lo = min(obs + pred + [v for v, _ in refs])
    hi = max(obs + pred + [v for v, _ in refs])
    if hi - lo < 1e-9:
        hi = lo + 1.0
    pad = (hi - lo) * 0.08
    lo -= pad
    hi += pad

    def row_of(value):
        return int(round((hi - value) / (hi - lo) * (height - 1)))

    canvas = [[" "] * width for _ in range(height)]

    def col_of(index):
        if n <= 1:
            return 0
        return int(round(index * (width - 1) / (n - 1)))

    for value, ch in refs:
        r = row_of(value)
        for c in range(width):
            canvas[r][c] = ch if canvas[r][c] == " " else canvas[r][c]

    for i, value in enumerate(pred):
        canvas[row_of(value)][col_of(i)] = "m"
    for i, value in enumerate(obs):
        r = row_of(value)
        c = col_of(i)
        canvas[r][c] = "o"

    ticks = []
    for r in range(height):
        value = hi - r * (hi - lo) / (height - 1)
        ticks.append("%5.2f|" % value)
    body = ["".join(row).rstrip() for row in canvas]
    out = [ticks[r] + body[r] for r in range(height)]
    out.append("      +" + "-" * (width - 1) + "> 时段序号 0..%d" % (n - 1))
    out.append("图例: o 实际发电量  m 未限发模型估算  N 调度通知限发  R 设备额定上限")
    return "\n".join(out)


def render_drill(case, model):
    result = review_case(case, model)
    return render_case_screen(result) + "\n\n功率曲线钻取:\n" + ascii_curve(case, model)


def render_board(summary):
    lines = []
    lines.append("限发事件核查台 · 48 次封样")
    lines.append("=" * 78)
    lines.append("判定计数: %s" % summary["verdict_counts"])
    lines.append("够格申领补偿件号 (%d): %s" % (
        summary["eligible_count"], ", ".join(summary["eligible_case_ids"]) or "（无）"))
    lines.append("补偿电量合计: %.4f kWh" % summary["total_claimable_energy_kwh"])
    lines.append("混合批次 vs 单站推理 最大电量差: %.3e kWh（红线 <= %.3f）-> %s" % (
        summary["batch_vs_single_max_diff_kwh"],
        BATCH_VS_SINGLE_ENERGY_TOL_KWH,
        "OK" if summary["criteria"]["batch_vs_single_within_0_03_kwh"] else "FAIL"))
    rr = summary["reverse_reconcile"]
    lines.append("差额公式反推复算件号列表严丝合缝: %s（能量最大差 %.3e kWh）" % (
        "OK" if rr["exact"] else "FAIL", rr["energy_max_abs_diff_kwh"]))
    for run in summary["shuffle_runs"]:
        lines.append("  打乱 seed=%s: 最大电量差 %.3e kWh, 合格件号集合一致=%s -> %s" % (
            run["shuffle_seed"], run["max_energy_diff_vs_original_kwh"],
            run["eligible_set_identical"],
            "OK" if run["within_0_03_kwh"] and run["eligible_set_identical"] else "FAIL"))
    lines.append("无通知自然平顶 %d 件，误入补偿通道: %s" % (
        summary["no_notice_case_count"],
        summary["no_notice_eligible_ids"] or "无（坚决拦截）"))
    lines.append("封样答案核对: %s" % (
        "全部一致" if not summary["sealed_key_mismatches"]
        else "不一致 %s" % summary["sealed_key_mismatches"]))
    lines.append("-" * 78)
    lines.append("%-10s %-14s %-22s %12s  %s" % (
        "件号", "电站", "判定", "估算kWh", "标记"))
    for r in summary["cases"]:
        flags = ",".join(r["evidence"]["flags"]) or "-"
        lines.append("%-10s %-14s %-22s %12.4f  %s" % (
            r["case_id"], r.get("station_id") or "-", r["verdict"],
            r["provisional_energy_kwh"], flags[:40]))
    lines.append("-" * 78)
    lines.append("总验收: %s" % ("全部通过" if summary["all_criteria_met"] else "存在未过项"))
    return "\n".join(lines)
