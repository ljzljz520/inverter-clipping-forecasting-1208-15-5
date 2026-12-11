"""Clipping / plateau labelling with per-cause evidence.

Two different physical stories can produce the *same* flat top:
  * "cap_adjustment": a dispatch/upper-limit setpoint is holding output down.
    The irradiance is high and live; the flat top sits exactly against a cap.
  * "cloud_shadow": a real cloud shadow lowered irradiance; power is flat
    because the sky is flat, with no cap pressing down on it.

The labeler keeps *both* pieces of evidence on every labelled point so a
downstream reviewer can tell the two apart, even when the observed power trace
looks identical.
"""

FLATNESS_TOL_KW = 0.03


def _neighbours(segment, index):
    n = len(segment)
    out = []
    if index - 1 >= 0:
        out.append(segment[index - 1])
    if index + 1 < n:
        out.append(segment[index + 1])
    return out


def _local_flatness(segment, index):
    """Max absolute deviation of observed power among self and neighbours."""
    pts = [segment[index]] + _neighbours(segment, index)
    vals = [p["observed_power_kw"] for p in pts]
    return max(vals) - min(vals)


def label_point(segment, index, model):
    """Return a label dict with the inferred cause and retained evidence."""
    point = segment[index]
    if not point.get("valid", True) or point.get("clean_power_kw") is None:
        return {"label": "invalid", "cause": None, "evidence": {}, "valid": False}

    unclipped_pred = model.predict_point(point)
    observed = point["observed_power_kw"]
    residual = unclipped_pred - observed          # >0 means output was held down
    flatness = _local_flatness(segment, index)
    irr = point["irradiance_wm2"]

    # Evidence kept for BOTH causes regardless of which wins:
    irr_reference = _reference_irradiance(segment, index)
    evidence = {
        "unclipped_pred_kw": unclipped_pred,
        "observed_kw": observed,
        "residual_kw": residual,
        "local_flatness_kw": flatness,
        "irradiance_wm2": irr,
        "irradiance_vs_local_reference_wm2": irr - irr_reference,
        "cap_kw": point["cap_kw"],
        "observed_minus_cap_kw": (observed - point["cap_kw"]) if point["cap_kw"] is not None else None,
        "temperature_c": point["temperature_c"],
    }

    if residual > FLATNESS_TOL_KW and flatness <= FLATNESS_TOL_KW:
        # Output is pinned below what the sky would allow, and it is flat.
        # Distinguish an upper-limit setpoint from a real cloud shadow.
        if point["cap_kw"] is not None and abs(observed - point["cap_kw"]) <= FLATNESS_TOL_KW:
            cause = "cap_adjustment"
            evidence["cause_reason"] = "flat top sits on a measured upper-limit setpoint"
        elif point["cap_kw"] is not None:
            cause = "cap_adjustment"
            evidence["cause_reason"] = "setpoint present; flat top tracks it"
        else:
            cause = "cloud_shadow"
            evidence["cause_reason"] = "pinned output without a setpoint implies shadowed sky"
        return {"label": "clipped", "cause": cause, "evidence": evidence, "valid": True}

    if flatness <= FLATNESS_TOL_KW:
        # Flat, but not pinned below the clean estimate -> natural plateau.
        # A real cloud shadow shows up as flat *because* irradiance is flat and
        # sits below the segment's earlier (clear) reference.
        irr_drop = irr_reference - irr
        if irr_drop > 40.0:
            cause = "cloud_shadow"
            evidence["cause_reason"] = "irradiance collapsed to a lower flat level (no setpoint)"
        else:
            cause = "natural_plateau"
            evidence["cause_reason"] = "flat sky at steady irradiance"
        evidence["irradiance_drop_wm2"] = irr_drop
        return {"label": "natural_plateau", "cause": cause, "evidence": evidence, "valid": True}

    return {"label": "unclipped", "cause": None, "evidence": evidence, "valid": True}


def _reference_irradiance(segment, index):
    """The segment's clear-sky-ish reference: the highest irradiance seen so far.

    Uses the running max so a later collapse still compares against the clear
    level the segment started from.
    """
    upto = segment[:index + 1]
    return max(p["irradiance_wm2"] for p in upto)


def label_segment(segment, model):
    return [label_point(segment, i, model) for i in range(len(segment))]


def label_dataset(dataset, model):
    """Label all segments; returns {kind: [labels...]} keyed per segment group."""
    out = {}
    for group in ("curtailment", "natural_plateau"):
        out[group] = [label_segment(seg, model) for seg in dataset[group]]
    out["cap_temperature"] = label_segment(dataset["cap_temperature"], model)
    return out


def cause_counts(labels):
    """Count inferred causes across a flat list of label dicts."""
    counts = {}
    for lab in labels:
        key = lab.get("cause") or lab.get("label")
        counts[key] = counts.get(key, 0) + 1
    return counts
