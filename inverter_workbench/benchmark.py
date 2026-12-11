"""Compute-throughput benchmark.

Target: >= 9000 *valid* time points/sec of training on 2 cores.

"Valid time point" means a sample that passes the validity filter and contributes
to a gradient. Points dropped by the filter are not counted as throughput.
"""

import time
import multiprocessing as mp

from .features import features
from .model import LinearPowerModel, INIT_WEIGHTS
from .trainer import valid_samples
from . import data

TARGET_POINTS_PER_SEC = 9000
BENCH_CORES = 2


def _train_chunk(args):
    """Train one seat over a chunk of samples; return (samples_used, checksum)."""
    samples, epochs, lr, seed_offset = args
    model = LinearPowerModel(INIT_WEIGHTS)
    used = 0
    for _ in range(epochs):
        for s in valid_samples(samples):
            grad, _ = model.gradient_features(features(s), s["clean_power_kw"])
            model.apply([g * 1e-4 for g in grad], lr)
            used += 1
    checksum = sum(abs(w) for w in model.weights)
    return used, checksum


def make_bench_samples(count):
    """A pool of valid training points reused across epochs."""
    rng = data.Lcg(data.SEED + 1)
    pts = []
    for k in range(count):
        irr = rng.uniform(300.0, 1000.0)
        temp = rng.uniform(10.0, 45.0)
        pts.append(data._point("bench", "bench", k, irr, temp, None, None))
    return pts


def run_benchmark(pool_size=3000, epochs=None, cores=BENCH_CORES, now=None):
    """Run the benchmark across `cores` workers and report points/sec.

    `pool_size` is the *total* number of distinct valid samples, split across the
    workers; each worker reuses its shard for `epochs` passes. Every counted
    point passes the validity filter and drives a real gradient + update.
    """
    samples = make_bench_samples(pool_size)
    if epochs is None:
        epochs = 400  # enough work to time reliably, still quick
    chunks = [samples[i::cores] for i in range(cores)]
    tasks = [(chunk, epochs, 1.0, i) for i, chunk in enumerate(chunks)]
    clock = now or time.perf_counter
    t0 = clock()
    if cores == 1:
        results = [_train_chunk(t) for t in tasks]
    else:
        with mp.get_context("fork").Pool(cores) as pool:
            results = pool.map(_train_chunk, tasks)
    elapsed = clock() - t0
    total_used = sum(r[0] for r in results)
    rate = total_used / elapsed if elapsed > 0 else float("inf")
    return {
        "cores": cores,
        "pool_size": pool_size,
        "epochs": epochs,
        "valid_points_used": total_used,
        "elapsed_s": elapsed,
        "points_per_sec": rate,
        "target": TARGET_POINTS_PER_SEC,
        "meets_target": rate >= TARGET_POINTS_PER_SEC,
    }
