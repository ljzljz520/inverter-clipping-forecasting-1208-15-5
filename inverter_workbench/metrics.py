"""Evaluation metrics for the workbench."""

PUBLISH_CAP_ADJUSTMENT = "publish_unclipped_headroom"
PUBLISH_CLOUD_SHADOW = "publish_observed"


def holdout_prediction_error(model, reference_model, holdout):
    """Max abs error of `model` vs centralized `reference_model` on unclipped holdout.

    Returns (max_abs_err, mean_abs_err, per_point).
    """
    max_err = 0.0
    total = 0.0
    per_point = []
    for p in holdout:
        pred = model.predict_point(p)
        ref = reference_model.predict_point(p)
        err = abs(pred - ref)
        per_point.append(err)
        total += err
        if err > max_err:
            max_err = err
    mean = total / len(holdout) if holdout else 0.0
    return max_err, mean, per_point


def cap_edge_kw(cap_segment):
    """Representative upper-limit edges for the temperature-varying-cap sample.

    Returns the median cap under each setpoint law (pre-change / post-change),
    so the shift in the limit is explicit.
    """
    change = cap_segment_change_index(cap_segment)
    pre, post = [], []
    for k, p in enumerate(cap_segment):
        if p["cap_kw"] is None:
            continue
        (pre if k < change else post).append(p["cap_kw"])
    pre.sort()
    post.sort()
    return {
        "pre_change_edge_kw": pre[len(pre) // 2] if pre else None,
        "post_change_edge_kw": post[len(post) // 2] if post else None,
        "change_index": change,
    }


def cap_segment_change_index(cap_segment):
    """Index where the setpoint law changes (detected from the cap sequence)."""
    prev = None
    last_jump = 0
    for k, p in enumerate(cap_segment):
        cap = p["cap_kw"]
        if cap is None:
            continue
        if prev is not None and cap - prev < -0.5:   # a downward setpoint step
            last_jump = k
        prev = cap
    return last_jump


def cap_edge_comparison(labels, cap_segment, edge_info, model):
    """Compare inference counts on both sides of each reading's upper limit, and
    the actually published available energy.

    A reading is ABOVE its upper-limit edge when the model's unclipped prediction
    exceeds that reading's cap (its output would be pinned); otherwise BELOW.

    Published available energy is reported two ways over the sample:
      * evidence-aware: cap_adjustment readings publish the unclipped headroom
        (recoverable), all others publish the measured output;
      * naive: always publish the measured output.
    """
    above = {"count": 0, "causes": {}}
    below = {"count": 0, "causes": {}}
    published_aware = 0.0
    published_naive = 0.0
    for p, lab in zip(cap_segment, labels):
        cap = p["cap_kw"]
        pred = model.predict_point(p)
        is_above = cap is not None and pred > cap
        side = above if is_above else below
        side["count"] += 1
        key = lab.get("cause") or lab.get("label") or "unclipped"
        side["causes"][key] = side["causes"].get(key, 0) + 1

        observed = p["observed_power_kw"]
        published_naive += observed
        if lab.get("cause") == "cap_adjustment":
            published_aware += lab["evidence"]["unclipped_pred_kw"]
        else:
            published_aware += observed
    return {
        "edge": edge_info,
        "above_edge": above,
        "below_edge": below,
        "published_energy_aware_kw": published_aware,
        "published_energy_naive_kw": published_naive,
        "recovered_headroom_kw": published_aware - published_naive,
    }


def summarize_labels(labels_by_group):
    """Aggregate cause counts per group."""
    from .labeler import cause_counts
    out = {}
    for group, per_segment in labels_by_group.items():
        flat = per_segment if group == "cap_temperature" else [l for seg in per_segment for l in seg]
        out[group] = cause_counts(flat)
    return out
