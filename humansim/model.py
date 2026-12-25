"""Portable V19 fit on historical county-by-profile sufficient statistics."""

from itertools import combinations
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, logit


def _layout(profiles, states, shape):
    x = np.asarray(profiles)
    if x.shape != (shape[1], 4) or not np.issubdtype(x.dtype, np.integer):
        raise ValueError("Expected four integer codes per profile")
    if (x < 0).any() or (x >= [13, 2, 8, 4]).any():
        raise ValueError("Profile codes outside the V19 grid")
    if np.shape(states) != (shape[0],):
        raise ValueError("Expected one state per county")
    return x.astype(int), np.unique(states, return_inverse=True)[1].ravel()


def _blocks(x, st, simple):
    """Geography, profile cell and inverse prior variance for each block."""
    county = np.arange(len(st))
    common = np.zeros_like(st)
    dims = (13, 2, 8, 4)

    def code(cols):
        z = np.zeros(len(x), int)
        for col in cols:
            z = dims[col] * z + x[:, col]
        return z

    yield common, code([]), 0.0001
    for j in range(4):
        yield common, x[:, j], 0.5
    if simple:
        return
    yield st, code([]), 5.0
    yield county, code([]), 13.0
    for j in range(4):
        yield st, x[:, j], 36.0
    for pair in combinations(range(4), 2):
        yield common, code(pair), 10.0
    for j in range(4):
        yield county, x[:, j], 12.0 if j == 2 else 120.0
    for triple in combinations(range(4), 3):
        yield common, code(triple), 45.0
    yield common, code(range(4)), 85.0
    for pair in [(0, 2), (2, 3), (0, 3)]:
        yield st, code(pair), 135.0
    yield county, code((0, 2)), 160.0
    yield county, code((2, 3)), 90.0
    band = np.array([0, 0, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3])[x[:, 0]]
    yield county, 8 * band + x[:, 2], 65.0


def _solve(codes, sizes, penalties, w, y, simple):
    offsets = np.cumsum([0] + sizes)
    reg = np.repeat(penalties, sizes)
    b = np.zeros(len(reg))
    b[0] = logit(np.clip(y.sum() / w.sum(), 1e-9, 1 - 1e-9))
    blocks = [slice(a, z) for a, z in zip(offsets, offsets[1:])]

    def count(i, values):
        return np.bincount(codes[i], values, minlength=sizes[i])

    def loss(eta, beta):
        return w @ np.logaddexp(0, eta) - y @ eta + 0.5 * (reg * beta) @ beta

    if simple:
        scale = np.sqrt(reg + 0.15 * np.concatenate([count(i, w) for i in range(len(codes))]))

        def objective(h):
            beta = h / scale
            eta = sum(beta[s][c] for s, c in zip(blocks, codes))
            diff = w * expit(eta) - y
            grad = np.concatenate([count(i, diff) for i in range(len(codes))])
            return loss(eta, beta), (grad + reg * beta) / scale

        res = minimize(objective, b * scale, jac=True, method="L-BFGS-B",
                       options=dict(maxiter=540, maxcor=6, ftol=3e-7, gtol=1e-5))
        if not res.success:
            raise RuntimeError(res.message)
        return np.split(res.x / scale, offsets[1:-1])

    # Damped block Newton sweeps with a linearized working response.
    eta = np.full(len(w), b[0])
    last = np.inf
    for step in range(240):
        val = loss(eta, b)
        if not np.isfinite(val) or val > last * 1.0001:
            raise RuntimeError("Unstable logit fit")
        if step > 6 and 0 <= last - val < 2e-8 * val:
            break
        if step == 239:
            if abs(last - val) >= 1e-6 * val:
                raise RuntimeError("Logit fit did not converge")
            break
        last = val
        p = expit(eta)
        fisher = w * p * (1 - p)
        change = np.zeros_like(w)
        update = np.empty_like(b)
        for i, (s, c) in enumerate(zip(blocks, codes)):
            grad = count(i, y - w * p - fisher * change) - reg[s] * b[s]
            update[s] = np.clip(grad / (reg[s] + count(i, fisher)), -0.75, 0.75)
            change += update[s][c]
        damp = min(1.0, 2 / max(1.0, np.max(np.abs(change))))
        b += damp * update
        eta += damp * change
    return np.split(b, offsets[1:-1])


def _logit_fit(w, yes, x, st, simple):
    a, i = np.nonzero(w)
    blocks = list(_blocks(x, st, simple))
    widths = [z.max() + 1 for _, z, _ in blocks]
    codes = [g[a] * d + z[i] for (g, z, _), d in zip(blocks, widths)]
    sizes = [(g.max() + 1) * d for (g, _, _), d in zip(blocks, widths)]
    reg = [r for _, _, r in blocks]
    pred = np.empty_like(yes)
    for j in range(yes.shape[2]):
        beta = _solve(codes, sizes, reg, w[a, i], yes[a, i, j], simple)
        eta = sum(b[g[:, None] * d + z] for b, (g, z, _), d in zip(beta, blocks, widths))
        pred[:, :, j] = expit(eta)
    return pred


def _rake(w, target, x, st):
    u = w.copy()
    target = target * (w.sum() / target.sum())
    cells = []
    for j, d in enumerate((13, 2, 8, 4)):
        c = st[:, None] * d + x[:, j]
        top = np.bincount(c.ravel(), target.ravel(), minlength=d * (st.max() + 1))
        bottom = np.bincount(c.ravel(), u.ravel(), minlength=len(top))
        for r in np.flatnonzero((top > 0) & (bottom == 0)):
            start = (r // d) * d
            k = start + 6 if j == 2 else r - 1
            if k < start or bottom[k] == 0 or top[k] == 0:
                k = start + np.argmax(np.minimum(top, bottom)[start:start + d])
            c[c == r] = k
        cells.append(c)
    cells.append(np.broadcast_to(np.arange(len(w))[:, None], w.shape))

    def margin(c, v):
        return np.bincount(c.ravel(), v.ravel())

    for _ in range(100):
        for c in cells:
            top, bottom = margin(c, target), margin(c, u)
            if np.any((top > 0) & (bottom == 0)):
                raise ValueError("Unsupported target margin")
            u *= np.divide(top, bottom, out=np.ones_like(top), where=bottom > 0)[c]
        gap = max(np.abs(margin(c, target) - margin(c, u)).sum() for c in cells) / u.sum()
        if gap < 1e-7:
            break
    if gap >= 1e-5:
        raise ValueError("Raking did not converge")
    return u


def aggregate(w, p):
    """Within-county weighted proportions, one column per item."""
    w, p = np.asarray(w, float), np.asarray(p, float)
    if p.ndim != 3 or p.shape[:2] != w.shape or not np.isfinite(p).all():
        raise ValueError("Expected finite county by profile by item values")
    if not np.isfinite(w).all() or np.any(w < 0) or np.any(w.sum(1) <= 0):
        raise ValueError("Each county needs positive total weight")
    return np.einsum("cp,cpj->cj", w, p) / w.sum(1)[:, None]


def _innovations(history, q):
    errors, variance = [], []
    mass = history[..., 0].sum(2)
    for h, n in zip(history, mass):
        errors.append(h[..., 2:].sum(1) / n[:, None] - aggregate(h[..., 0], q))
        variance.append((h[..., 1, None] * q * (1 - q)).sum(1) / n[:, None]**2)
    root = np.einsum("tc,tcj->tj", mass / mass.sum(1, keepdims=True), errors)
    centered = np.stack(errors) - root[:, None]
    d = centered[-1] - centered[:-1].mean(0)
    v = variance[-1] + np.sum(variance[:-1], axis=0) / (len(history) - 1)**2
    extra = np.maximum(0, (np.minimum(d*d, 18*v) - v).mean(0))
    z = d / np.sqrt((d*d).mean(0) + 1e-12)
    cov = 0.65 * np.diag(extra) + 0.35 * (z.T @ z / len(d)) * np.sqrt(np.outer(extra, extra))
    local = np.array([u @ np.linalg.solve(cov + np.diag(m + 1e-8), cov) for u, m in zip(d, v)])
    shift = np.clip(0.7 * local + root[-1] + 0.15 * (root[-1] - root[-2]), -0.045, 0.045)
    w = history[-1, ..., 0]
    mu = aggregate(w, q)
    target = np.clip(mu + shift, 1e-6, 1 - 1e-6)
    eta = logit(np.clip(q, 1e-6, 1 - 1e-6))
    offset = logit(target) - logit(np.clip(mu, 1e-6, 1 - 1e-6))
    for _ in range(15):
        p = expit(eta + offset[:, None, :])
        gap = aggregate(w, p) - target
        if np.max(np.abs(gap)) < 1e-9:
            return p
        offset -= np.clip(gap / np.maximum(aggregate(w, p * (1 - p)), 1e-7), -3, 3)
    if np.max(np.abs(gap)) >= 1e-6:
        raise RuntimeError("County intercept adjustment failed")
    return p


def _valid(a):
    return (np.all(np.isfinite(a)) and np.all(a >= 0)
            and np.all(a[..., 2:] <= a[..., :1] + 1e-9)
            and np.all(a[..., 0].sum(-1) > 0)
            and np.all((a[..., 0] > 0) == (a[..., 1] > 0)))


def fit(history, profiles, states, years, forecast_year, *, target=None):
    """Fit V19 or its raked logit comparator. See docs/methods.md for array contracts.

    Each year's weights must already have mean one across respondents.
    Pass the unlabelled target roster mass to fit the comparator.
    """
    h, years = np.asarray(history, float), np.asarray(years)
    if h.ndim != 4 or min(h.shape) < 1 or h.shape[0] < 2 or h.shape[-1] < 3 or not _valid(h):
        raise ValueError("Invalid annual sufficient statistics")
    if (years.shape != (len(h),) or not np.all(np.diff(years) > 0)
            or not years[-1] < forecast_year):
        raise ValueError("Training years must increase and precede the forecast")
    x, st = _layout(profiles, states, h.shape[1:3])
    decay = 0.78 ** (forecast_year - 1 - years)
    w = np.einsum("t,tcp->cp", decay, h[..., 0])
    yes = np.einsum("t,tcpj->cpj", decay, h[..., 2:])
    if target is None:
        q = _innovations(h, _logit_fit(w, yes, x, st, False))
    else:
        t = np.asarray(target, float)
        if t.shape != w.shape or not np.isfinite(t).all() or (t < 0).any() or (t.sum(1) <= 0).any():
            raise ValueError("Invalid roster mass")
        u = _rake(w, t, x, st)
        yes *= np.divide(u, w, out=np.zeros_like(w), where=w > 0)[..., None]
        q = _logit_fit(u, yes, x, st, True)
    return np.clip(q, 1e-6, 1 - 1e-6).astype("float32").astype(float)


def calibrate(probability, calibration, states):
    """Apply the same state logit and county correction to either model.

    Only calibration households contribute outcomes. Uses nonnegative main
    weights. The survey-replicate replay uses stored moments separately.
    """
    p = np.asarray(probability, float)
    h = np.asarray(calibration, float)
    if (p.ndim != 3 or min(p.shape) < 1 or not np.all((p > 0) & (p < 1))
            or h.shape != p.shape[:2] + (p.shape[2] + 2,) or not _valid(h)
            or np.shape(states) != (len(p),)):
        raise ValueError("Invalid probabilities, calibration statistics or state labels")
    st = np.unique(states, return_inverse=True)[1].ravel()
    out = np.empty_like(p)
    for s in np.unique(st):
        mask = st == s
        q = logit(p[mask])
        w, square, yes = h[mask, :, :1], h[mask, :, 1:2], h[mask, :, 2:]
        scale = w.sum() / square.sum()
        b, slope = np.zeros(q.shape[-1]), np.ones(q.shape[-1])
        for _ in range(18):
            z = expit(b + slope * q)
            r = (yes - w * z) * scale
            v = w * z * (1 - z) * scale
            d0 = r.sum((0, 1)) - 12 * b
            d1 = (r * q).sum((0, 1)) + 24 * (1 - slope)
            h00 = v.sum((0, 1)) + 12
            h01 = (v * q).sum((0, 1))
            h11 = (v * q**2).sum((0, 1)) + 24
            det = h00 * h11 - h01**2
            db = (d0 * h11 - d1 * h01) / det
            ds = (d1 * h00 - d0 * h01) / det
            step = np.maximum(1, np.maximum(abs(db) / 2, abs(ds) / 0.75))
            b += db / step
            slope += ds / step
            if max(abs(db).max(), abs(ds).max()) < 1e-8:
                break
        z = expit(b + slope * q)
        residual = (yes - w * z).sum(1)
        info = (w * z * (1 - z)).sum(1)
        noise = (square * z * (1 - z)).sum(1)
        denom = w.sum(1)**2
        raw = ((residual**2 - noise) / denom).sum(0)
        between = (np.maximum(0, raw) + 4 * 0.000025) / (len(z) + 4)
        ratio = between / (between + noise / denom)
        shift = np.clip(ratio * residual / np.maximum(info, 1e-15), -1.5, 1.5)
        out[mask] = expit(b + slope * q + shift[:, None])
    return out
