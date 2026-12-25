"""V23 ensemble objectives and the V30 three-period correction."""

import numpy as np
from scipy.optimize import minimize


def _geometry(states):
    if np.ndim(states) != 1 or not len(states):
        raise ValueError("One state label per county is required")
    _, st = np.unique(states, return_inverse=True)
    st = st.ravel()
    group = np.eye(st.max() + 1)[st]
    return st, group / group.sum(0)


def _simplex(size, objective):
    if size == 1:
        return np.ones(1)
    prior = np.full(size, 1 / size)
    result = minimize(objective, prior, jac=True, method="SLSQP",
                      bounds=[(0, 1)] * size,
                      constraints={"type": "eq", "fun": lambda x: x.sum() - 1,
                                   "jac": lambda x: np.ones_like(x)},
                      options={"ftol": 1e-12, "maxiter": 800})
    w = result.x
    if not result.success and (abs(w.sum() - 1) >= 1e-8 or result.jac @ w - result.jac.min() >= 1e-5):
        raise RuntimeError(result.message)
    w = w.clip(0, 1)
    return w / w.sum()


def profile_weights(gram, county_errors, states):
    """V23 per-item profile mixture from a weighted residual Gram matrix."""
    _, group = _geometry(states)
    e = np.asarray(county_errors, float)
    g = np.asarray(gram, float)
    if (e.ndim != 2 or e.shape[0] != len(states) or not e.shape[1]
            or g.shape != (e.shape[1],) * 2 or not np.isfinite(e).all()
            or not np.isfinite(g).all() or not np.allclose(g, g.T)
            or np.linalg.eigvalsh(g).min() < -1e-9):
        raise ValueError("Invalid error matrix or Gram matrix")
    v = g + (e.T * group.mean(1)) @ e + np.eye(len(g)) * 1e-5
    v = (v + v.T) / 2
    v = (v - v.min()) * 1000
    return _simplex(len(g), lambda w: (w @ v @ w, 2 * v @ w))


def rate_weights(rates, observed, states):
    """V23 rate mixture for one item, fitted on a distinct development sample."""
    st, group = _geometry(states)
    x, y = np.asarray(rates, float), np.asarray(observed, float)
    if (x.ndim != 2 or x.shape[0] != len(st) or not x.shape[1] or y.shape != (len(st),)
            or not np.isfinite(x).all() or not np.all((0 <= y) & (y <= 1))):
        raise ValueError("Invalid county rates or observations")
    e = 100 * (x - y[:, None])
    prior = 1 / e.shape[1]

    def objective(w):
        diff = e @ w
        risk = np.hypot(diff, 0.30)
        means = risk @ group
        rms = np.sqrt(np.mean(means**2))
        weight = 0.5 * group.mean(1) * (1 + means[st] / rms)
        val = 0.5 * (means.mean() + rms) + 0.015 * np.sum((w - prior)**2)
        return val, e.T @ (weight * diff / risk) + 0.03 * (w - prior)

    return _simplex(x.shape[1], objective)


def adaptive_shift(errors, states, *, return_gains=False):
    """V30 estimated correction from three years of residuals.

    Shape (3, items, models, counties). Positive errors indicate underprediction.
    Only moment estimation excludes the target state. Centering uses all states.
    """
    st, group = _geometry(states)
    x = np.asarray(errors, float)
    if (x.ndim != 4 or x.shape[0] != 3 or x.shape[-1] != len(st)
            or not x.shape[1] or not x.shape[2] or group.shape[1] < 2
            or not np.isfinite(x).all()):
        raise ValueError("Expected three periods, nonempty items and models, and at least two states")
    r = x - (x @ group.mean(1))[..., None]
    state = r @ group
    within = r - state[..., st]

    def exclude(v):
        return (v.sum(-1, keepdims=True) - v) / (v.shape[-1] - 1)

    def gain(local):
        def product(i, j):
            if local:
                return exclude((within[i] * within[j]) @ group)
            return exclude(state[i] * state[j]) - exclude(state[i]) * exclude(state[j])

        power = sum(product(i, i) for i in range(3)) / 3
        cross = (product(0, 1) + product(0, 2) + product(1, 2)) / 3

        def ratio(a, b):
            return np.clip(a / np.maximum(b, 1e-12), 0, 1)

        rho = 0.5 * (ratio(cross, power) +
                     ratio(cross.sum(0, keepdims=True), power.sum(0, keepdims=True)))
        return (3 * rho / (1 + 2 * rho))[..., st]

    regional, local = gain(False), gain(True)
    avg = r.mean(0)
    region = (avg @ group)[..., st]
    shift = regional * region + local * (avg - region)
    return (shift, regional, local) if return_gains else shift


def align(probability, weight, target):
    """Match each county's target by a bounded logistic step and linear tail."""
    from .model import aggregate

    p, w, t = (np.asarray(x, float) for x in (probability, weight, target))
    mu = aggregate(w, p)
    if t.shape != mu.shape or not np.all((t >= 0) & (t <= 1)) or np.any((p < 0) | (p > 1)):
        raise ValueError("Incompatible targets or probabilities outside [0, 1]")
    curve = aggregate(w, p * (1 - p))
    step = np.clip((t - mu) / np.maximum(curve, 1e-14), -1, 1)
    mid = mu + step * curve
    edge = (t > mid).astype(float)
    frac = np.divide(t - mid, edge - mid, out=np.zeros_like(t), where=np.abs(t - mid) >= 1e-12)
    adjusted = p + step[:, None] * p * (1 - p)
    return np.clip(adjusted * (1 - frac[:, None]) + (frac * edge)[:, None], 0, 1)
