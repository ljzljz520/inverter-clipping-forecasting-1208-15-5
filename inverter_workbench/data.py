"""Deterministic synthetic dataset for the clipping-label workbench.

All data is generated from a fixed seed and a hand-rolled LCG so results are
bit-reproducible across machines and Python versions.

Dataset contents
----------------
- 40 curtailment-limited ("limit dispatch") segments: irradiance is high and
  lively, but the inverter holds output at a cap -> clipped plateau.
- 40 natural-plateau segments: a cloud shadow drops irradiance and it stays
  flat, so power is flat without any cap -> unclipped plateau.
- 1 temperature-varying-cap sample: the cap threshold follows a
  temperature-dependent law and *changes law once more than half of a batch of
  readings has gone by*.
- an unclipped holdout set (never used for training) for reference checks.
- invalid-only points used to build trailing batches that filter to empty.
"""

import math

# Ground-truth "unclipped" power surface (kW). Sensors map to this via features
# irr = W/m2 / 1000, dt = (T - 25) / 10:
#   0.9 + 4.2*irr - 0.5*dt + 0.25*irr*dt - 0.15*irr^2 - 0.03*dt^2
TRUE_WEIGHTS = (0.9, 4.2, -0.5, 0.25, -0.15, -0.03)

CURTAILMENT_COUNT = 40
NATURAL_PLATEAU_COUNT = 40
SEED = 20241211
CAP_TEMPERATURE_BATCH_SIZE = 50  # readings in the temperature-varying-cap batch


def _clean_power(irradiance_wm2, temperature_c):
    irr = irradiance_wm2 / 1000.0
    dt = (temperature_c - 25.0) / 10.0
    return (0.9 + 4.2 * irr - 0.5 * dt + 0.25 * irr * dt
            - 0.15 * irr * irr - 0.03 * dt * dt)


class Lcg:
    """Small deterministic 64-bit LCG (Numerical Recipes constants)."""

    _A = 6364136223846793005
    _C = 1442695040888963407
    _M = (1 << 64) - 1

    def __init__(self, seed):
        self.state = seed & self._M

    def u64(self):
        self.state = (self.state * self._A + self._C) & self._M
        return self.state

    def uniform(self, lo, hi):
        return lo + (hi - lo) * (self.u64() / float(1 << 64))

    def randint(self, lo, hi):
        return lo + (self.u64() % (hi - lo + 1))

    def gauss(self):
        u1 = max(self.uniform(0.0, 1.0), 1e-12)
        u2 = self.uniform(0.0, 1.0)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)


def _point(segment_id, kind, index, irradiance_wm2, temperature_c, cap_kw,
           plateau_cause, valid=True, batch_id=None):
    clean = _clean_power(irradiance_wm2, temperature_c)
    if cap_kw is None:
        observed = clean
        clipped = False
    else:
        observed = min(clean, cap_kw)
        clipped = clean > cap_kw + 1e-9
    return {
        "segment_id": segment_id,
        "kind": kind,
        "index": index,
        "irradiance_wm2": irradiance_wm2,
        "temperature_c": temperature_c,
        "clean_power_kw": clean,
        "cap_kw": cap_kw,
        "observed_power_kw": observed,
        "clipped": clipped,
        "plateau_cause": plateau_cause,
        "valid": valid,
        "batch_id": batch_id,
    }


def _curtailment_segment(rng, segment_index):
    sid = "curt-%02d" % segment_index
    length = rng.randint(40, 60)
    base_irr = rng.uniform(900.0, 1080.0)
    base_temp = rng.uniform(28.0, 46.0)
    # Cap sits ~70-82% of the segment's nominal clean output.
    nominal = _clean_power(base_irr, base_temp)
    cap = nominal * rng.uniform(0.70, 0.82)
    points = []
    for k in range(length):
        irr = base_irr + rng.gauss() * 12.0
        temp = base_temp + rng.gauss() * 1.2
        points.append(_point(sid, "curtailment", k, irr, temp, cap,
                             "cap_adjustment"))
    return points


def _natural_plateau_segment(rng, segment_index):
    sid = "natp-%02d" % segment_index
    length = rng.randint(40, 60)
    # A cloud passes: irradiance ramps down over the first few readings, then
    # holds at a lower, flat level (the "natural" plateau).
    high_irr = rng.uniform(820.0, 1000.0)
    shadow_irr = high_irr * rng.uniform(0.45, 0.62)
    base_temp = rng.uniform(18.0, 34.0)
    ramp = max(3, length // 8)
    points = []
    for k in range(length):
        if k < ramp:
            frac = k / float(ramp)
            irr = high_irr + (shadow_irr - high_irr) * frac
        else:
            irr = shadow_irr + rng.gauss() * 0.4
        temp = base_temp + rng.gauss() * 0.3
        points.append(_point(sid, "natural_plateau", k, irr, temp, None,
                             "cloud_shadow"))
    return points


def _cap_temperature_segment(rng):
    """Cap threshold varies with temperature; the setpoint law changes once more
    than half of the batch of readings has been read.

    Batch has CAP_TEMPERATURE_BATCH_SIZE readings. With N readings the change
    index is floor(N/2) + 1, i.e. the first reading for which more than half of
    the batch has already gone by.

    The pre-change law sets a high ceiling (sky output stays *below* it, so the
    inverter is unconstrained); the switched law sets a low ceiling (sky output
    is *above* it, so output is pinned). This puts readings on both sides of the
    shifted upper-limit edge while the change lands past the halfway mark.
    """
    sid = "captemp-00"
    n = CAP_TEMPERATURE_BATCH_SIZE
    change_index = n // 2 + 1  # 26 for n=50: change happens past the halfway mark
    points = []
    for k in range(n):
        temp = 30.0 + 0.5 * k + rng.gauss() * 0.25   # ~30 C .. ~55 C
        irr = 900.0 + rng.gauss() * 6.0
        if k < change_index:
            cap = 4.90 + 0.020 * (temp - 25.0)        # high ceiling: unconstrained
        else:
            cap = 3.10 + 0.010 * (temp - 25.0)        # low ceiling: pins output
        points.append(_point(sid, "cap_temperature", k, irr, temp, cap,
                             "cap_adjustment", batch_id="captemp"))
    return points, change_index


def _holdout_points(rng, count=200):
    points = []
    for k in range(count):
        irr = rng.uniform(300.0, 1000.0)
        temp = rng.uniform(10.0, 45.0)
        points.append(_point("holdout", "holdout", k, irr, temp, None, None,
                             valid=True))
    return points


def make_invalid_batch(n, tag="invalid"):
    """A batch whose points all fail the validity filter -> filters to empty."""
    pts = []
    for k in range(n):
        pts.append({
            "segment_id": tag, "kind": "invalid", "index": k,
            "irradiance_wm2": 0.0, "temperature_c": 0.0,
            "clean_power_kw": None, "cap_kw": None,
            "observed_power_kw": None, "clipped": False,
            "plateau_cause": None, "valid": False, "batch_id": tag,
        })
    return pts


def build_dataset(seed=SEED):
    rng = Lcg(seed)
    curtailment = [_curtailment_segment(rng, i) for i in range(CURTAILMENT_COUNT)]
    natural = [_natural_plateau_segment(rng, i) for i in range(NATURAL_PLATEAU_COUNT)]
    cap_temp, cap_temp_change_index = _cap_temperature_segment(rng)
    holdout = _holdout_points(rng)
    return {
        "curtailment": curtailment,
        "natural_plateau": natural,
        "cap_temperature": cap_temp,
        "cap_temperature_change_index": cap_temp_change_index,
        "holdout": holdout,
    }


def flatten(segments):
    out = []
    for seg in segments:
        out.extend(seg)
    return out
