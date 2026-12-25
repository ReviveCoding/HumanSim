"""Apply the fitted V23 mixture to calibrated base probabilities, one state at a time."""
import argparse
import hashlib
import io
from pathlib import Path

import numpy as np

from .extensions import align
from .model import aggregate

DIGEST = "2902c30ad65cb72e7650141797cdff7b832ba70e0f5c700ce94370f77cf0a373"


def predict(weights, year, county, mass, base):
    ids = np.asarray(county)
    w = np.asarray(mass, float)
    x = np.asarray(base, float)
    if ids.ndim != 1 or ids.dtype.kind not in "iu" or not len(ids) or year not in (2006, 2007):
        raise ValueError("Expected ACS 2006 or 2007 and integer county codes")
    codes = weights["county"]
    if not np.array_equal(np.sort(ids), codes[codes // 1000 == ids[0] // 1000]):
        raise ValueError("Supply each study county in one state exactly once")
    if w.ndim != 2 or len(w) != len(ids) or x.shape != (*w.shape, 6, 13):
        raise ValueError("Expected county by profile mass and six items by 13 models")
    if not np.isfinite(x).all() or np.any((x < 0) | (x > 1)):
        raise ValueError("Invalid base probabilities")
    rate = aggregate(w, x.reshape(*w.shape, 78)).reshape(len(ids), 6, 13)
    profile = np.einsum("cpjm,jm->cpj", x, weights["beta"])
    offset = weights[f"offset{year}"][:, np.searchsorted(codes, ids)].T
    target = offset + np.einsum("cjm,jm->cj", rate, weights["alpha"])
    target += np.einsum("jm,jm->j", rate.mean(0), weights["gamma"])
    target = target.clip(0, 1)
    adjusted = align(profile, w, target)
    np.testing.assert_allclose(aggregate(w, adjusted), target, atol=1e-9, rtol=0)
    return adjusted, target


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("weights", type=Path)
    p.add_argument("--year", type=int, required=True, choices=(2006, 2007))
    p.add_argument("--input", type=Path)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    if bool(args.input) != bool(args.output):
        p.error("Supply --input and --output together")
    data = args.weights.read_bytes()
    if hashlib.sha256(data).hexdigest() != DIGEST:
        p.error("Weight digest mismatch")
    with np.load(io.BytesIO(data), allow_pickle=False) as f:
        weights = dict(f)
    if args.input:
        with np.load(args.input, allow_pickle=False) as f:
            y, rate = predict(weights, args.year, f["county"], f["mass"], f["base"])
            with args.output.open("xb") as out:
                np.savez_compressed(out, county=f["county"], probability=y, rate=rate)
    else:
        rng = np.random.default_rng(23)
        codes = weights["county"]
        for state in np.unique(codes // 1000):
            ids = codes[codes // 1000 == state]
            w = rng.uniform(1, 10, (len(ids), 5))
            predict(weights, args.year, ids, w, rng.random((*w.shape, 6, 13)))
        print(f"{args.year}: checked {len(codes)} counties on synthetic inputs")


if __name__ == "__main__":
    main()
