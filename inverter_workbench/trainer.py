"""Centralized and two-seat trainers.

Both start from the *same* initial weights. A training "step" is one gradient
aggregation over one batch followed by exactly one parameter update.

Critical rule: a batch is filtered for validity before it is used. If the
filtered batch is empty, the step counter does NOT advance -- we skip the batch
without consuming a step. This matters for a trailing all-invalid batch: it
must never bump the step number or push training past its step budget.
"""

from .features import features
from .model import LinearPowerModel, INIT_WEIGHTS

DEFAULT_LR = 0.05
DEFAULT_STEPS = 3
DEFAULT_BATCH_SIZE = 27  # fallback when a caller does not size batches explicitly


def default_batches(samples, batch_size=DEFAULT_BATCH_SIZE):
    samples = list(samples)
    return [samples[i:i + batch_size] for i in range(0, len(samples), batch_size)]


def valid_samples(batch):
    """The validity filter every batch must pass through before training."""
    return [s for s in batch if s.get("valid", True) and s.get("clean_power_kw") is not None]


def gradient_sum(model, samples):
    """Sum of per-sample gradients and the count of samples actually used."""
    total = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    used = 0
    for s in samples:
        grad, _ = model.gradient_features(features(s), s["clean_power_kw"])
        for i in range(6):
            total[i] += grad[i]
        used += 1
    return total, used


class TrainingLog:
    def __init__(self):
        self.updates = 0            # completed parameter updates == step number
        self.empty_batches_skipped = 0
        self.batches_seen = 0
        self.used_sample_counts = []  # used-sample count per completed step
        self.weights_after = []

    @property
    def step(self):
        return self.updates

    def record_update(self, model, used):
        self.updates += 1
        self.used_sample_counts.append(used)
        self.weights_after.append(list(model.weights))

    def as_dict(self):
        return {
            "updates": self.updates,
            "step": self.step,
            "empty_batches_skipped": self.empty_batches_skipped,
            "batches_seen": self.batches_seen,
            "used_sample_counts": list(self.used_sample_counts),
        }


def run_centralized(train_samples, batch_size=DEFAULT_BATCH_SIZE,
                    max_steps=DEFAULT_STEPS, lr=DEFAULT_LR,
                    initial_weights=INIT_WEIGHTS, extra_batches=None):
    """Classic single-seat training. Returns (model, log)."""
    model = LinearPowerModel(initial_weights)
    log = TrainingLog()
    batches = default_batches(train_samples, batch_size)
    if extra_batches:
        batches = batches + list(extra_batches)
    for batch in batches:
        usable = valid_samples(batch)
        if not usable:
            # Empty after filtering: never consumes a step or bumps the number.
            log.batches_seen += 1
            log.empty_batches_skipped += 1
            continue
        if log.updates >= max_steps:
            break
        log.batches_seen += 1
        grad, used = gradient_sum(model, usable)
        model.apply([g / used for g in grad], lr)
        log.record_update(model, used)
    return model, log


def split_two_seats(samples):
    """Shard saturated samples across two seats, keeping both causes represented.

    Even-indexed samples -> seat A, odd-indexed -> seat B. Centralized order is
    preserved so partial-gradient sums recombine to the centralized sum.
    """
    samples = list(samples)
    return samples[0::2], samples[1::2]


def _split_batch_across_seats(batch, seat_a_ids, seat_b_ids):
    a, b = [], []
    for pos, s in enumerate(batch):
        if pos in seat_a_ids:
            a.append(s)
        elif pos in seat_b_ids:
            b.append(s)
        else:
            # Fallback so no sample is lost if the shard split is unusual.
            (a if len(a) <= len(b) else b).append(s)
    return a, b


def run_two_seat(train_samples, batch_size=DEFAULT_BATCH_SIZE,
                 max_steps=DEFAULT_STEPS, lr=DEFAULT_LR,
                 initial_weights=INIT_WEIGHTS, extra_batches=None):
    """Train on two seats and recombine per-step partial gradients.

    Each seat keeps its own shard of the batch, computes a partial gradient sum,
    and the update uses the aggregate. Numerically this reproduces centralized
    training (up to float summation order). Returns (model, log, seat_info).
    """
    seat_a, seat_b = split_two_seats(train_samples)
    model = LinearPowerModel(initial_weights)
    log = TrainingLog()
    seat_info = {
        "seat_a_samples": len(seat_a),
        "seat_b_samples": len(seat_b),
        "seat_a_segments": sorted({s["segment_id"] for s in seat_a}),
        "seat_b_segments": sorted({s["segment_id"] for s in seat_b}),
        "per_step_used": [],
    }
    batches = default_batches(train_samples, batch_size)
    if extra_batches:
        batches = batches + list(extra_batches)
    # Re-derive which global batch positions belong to which shard by identity.
    a_ids = {id(s) for s in seat_a}
    b_ids = {id(s) for s in seat_b}
    for batch in batches:
        a_batch, b_batch = _split_batch_across_seats(batch, a_ids, b_ids)
        a_usable = valid_samples(a_batch)
        b_usable = valid_samples(b_batch)
        used = len(a_usable) + len(b_usable)
        if used == 0:
            # Filters to empty: skip without consuming a step.
            log.batches_seen += 1
            log.empty_batches_skipped += 1
            continue
        if log.updates >= max_steps:
            break
        log.batches_seen += 1
        grad_a, n_a = gradient_sum(model, a_usable)
        grad_b, n_b = gradient_sum(model, b_usable)
        agg = [ga + gb for ga, gb in zip(grad_a, grad_b)]
        model.apply([g / used for g in agg], lr)
        log.record_update(model, used)
        seat_info["per_step_used"].append({"seat_a": n_a, "seat_b": n_b})
    return model, log, seat_info
