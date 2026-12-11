"""A fixed, small linear power model.

The model predicts the *unclipped* power (kW) from sensor-only features. It is
deliberately tiny: the workbench is about label semantics and sharded-vs-
centralized training equivalence, not model capacity.
"""

from .features import FEATURE_DIM, features, features_from_sensors

# Deliberately small, physically plausible starting point. "Same initial
# weights" for every training run means this exact tuple.
INIT_WEIGHTS = (0.0, 4.8, -0.6, 0.3, -0.2, -0.05)

assert len(INIT_WEIGHTS) == FEATURE_DIM


class LinearPowerModel:
    def __init__(self, weights=INIT_WEIGHTS):
        if len(weights) != FEATURE_DIM:
            raise ValueError("expected %d weights, got %d" % (FEATURE_DIM, len(weights)))
        self.weights = list(weights)

    def copy(self):
        return LinearPowerModel(self.weights)

    def predict_features(self, x):
        w = self.weights
        return (w[0] * x[0] + w[1] * x[1] + w[2] * x[2]
                + w[3] * x[3] + w[4] * x[4] + w[5] * x[5])

    def predict_sensors(self, irradiance_wm2, temperature_c):
        return self.predict_features(features_from_sensors(irradiance_wm2, temperature_c))

    def predict_point(self, point):
        return self.predict_sensors(point["irradiance_wm2"], point["temperature_c"])

    def gradient_features(self, x, y):
        """Return (per-weight gradient, error) for one squared-loss sample."""
        pred = self.predict_features(x)
        err = pred - y
        return [err * x[0], err * x[1], err * x[2], err * x[3], err * x[4], err * x[5]], err

    def apply(self, grad, lr):
        self.weights = [wi - lr * gi for wi, gi in zip(self.weights, grad)]

    def __eq__(self, other):
        return isinstance(other, LinearPowerModel) and self.weights == other.weights

    def max_param_diff(self, other):
        return max(abs(a - b) for a, b in zip(self.weights, other.weights))


def _solve_linear(a, b):
    """Solve a x = b by Gaussian elimination with partial pivoting (dense)."""
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(m[r][col]))
        if abs(m[pivot][col]) < 1e-15:
            continue
        m[col], m[pivot] = m[pivot], m[col]
        inv = 1.0 / m[col][col]
        for r in range(col + 1, n):
            factor = m[r][col] * inv
            if factor == 0.0:
                continue
            for c in range(col, n + 1):
                m[r][c] -= factor * m[col][c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        s = m[r][n] - sum(m[r][c] * x[c] for c in range(r + 1, n))
        x[r] = s / m[r][r] if m[r][r] != 0 else 0.0
    return x


def fit_least_squares(samples, ridge=1e-9):
    """Converged reference fit of the unclipped surface via normal equations.

    Used only as a labeling/reference model; the actual training comparison uses
    the deliberately tiny 3-step SGD runs from INIT_WEIGHTS.
    """
    xs = [features(s) for s in samples]
    ys = [s["clean_power_kw"] for s in samples]
    ata = [[0.0] * FEATURE_DIM for _ in range(FEATURE_DIM)]
    aty = [0.0] * FEATURE_DIM
    for x, y in zip(xs, ys):
        for i in range(FEATURE_DIM):
            aty[i] += x[i] * y
            for j in range(FEATURE_DIM):
                ata[i][j] += x[i] * x[j]
    for i in range(FEATURE_DIM):
        ata[i][i] += ridge
    weights = _solve_linear(ata, aty)
    return LinearPowerModel(weights)
