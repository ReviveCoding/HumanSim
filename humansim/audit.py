"""Recompute paired statistical decisions from published aggregate losses."""

from collections import defaultdict
from pathlib import Path
import argparse
import csv
import hashlib
import math

import numpy as np
from scipy.special import stdtrit

# Years, trial indices, simultaneous comparison family size, jurisdictions
DESIGNS = {
    19: ({2017: 6, 2019: 7}, 12, 43),
    23: ({2006: 11, 2007: 12}, 30, 44),
    30: ({2001: 19, 2002: 20}, 88, 43),
}


def require(condition, label):
    if not condition:
        raise ValueError(label)


def close(a, b, label):
    if not math.isclose(float(a), float(b), abs_tol=2e-11, rel_tol=1e-9):
        raise ValueError(f"{label} differs: {a} vs {b}")


def load_table(file):
    with file.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def summarize_replicates(d):
    """Reduce replicate departures [replicate, jurisdiction, metric] to moments."""
    d = np.asarray(d, float)
    if d.ndim != 3 or len(d) not in (80, 320) or not np.isfinite(d).all():
        raise ValueError("Expected 80 ACS or 320 BRFSS replicate departures")

    def moments(a):
        return [(a.sum(1)**2).sum(0), (a**2).sum((0, 1))]

    if len(d) == 80:
        return np.stack(moments(d))
    full, half = np.split(d, 2)
    return np.stack(moments(full) + moments(half) + moments(full - full.mean(0)))


def bounds(diff, sums, k, family, share):
    """One metric, smaller is better. Returns both upper limits and the sign test."""
    n = len(diff)
    alpha = 0.005 * share / k / (k + 1)
    critical = -stdtrit(n - 1, alpha / (4 * family))
    wins = int(np.count_nonzero(diff < 0))
    tail = sum(math.comb(n, j) for j in range(wins, n + 1)) / 2**n
    adjusted = min(1.0, 2 * family * tail)
    state = diff.std(ddof=1) / np.sqrt(n)
    if len(sums) == 2:
        se = alt = max(state, np.sqrt(4 * max(sums) / 80) / n)
    else:
        se = max(state, np.sqrt(max(sums[4:]) / 159) / n, 2 * np.sqrt(max(sums[2:4]) / 160) / n)
        alt = max(state, np.sqrt(max(sums[:2]) / 160) / n)
    mu = diff.mean()
    return mu + critical * se, mu + critical * alt, wins, adjusted, alpha


def replay(root, v, year, table):
    years, family, states = DESIGNS[v]
    k = years[year]
    rows = [r for r in table if int(r["year"]) == year]
    lookup = {(r.get("model", r.get("comparison")), r.get("domain", "county")): r for r in rows}
    require(len(lookup) == len(rows), f"duplicate rows for {year}")
    with np.load(root / f"v{v}_{year}.npz", allow_pickle=False) as z:
        loss, pairs, names, sums = (z[key] for key in ("loss", "pairs", "names", "sums"))
    require(loss.shape == (len(names), states, 2 if v == 19 else 3), "loss dimensions")
    require(np.isfinite(loss).all() and np.isfinite(sums).all() and (sums >= 0).all(), "invalid losses")
    domains = ["county"]
    if v != 19:
        domains.append("county_age_secondary" if v == 23 else "county_age")
    outputs = []
    for index, (m, h) in enumerate(pairs):
        for dim, domain in enumerate(domains, 1):
            label = (names[m], domain)
            r = lookup.pop(label)
            share = 1.0 if v == 19 else (0.8 if dim == 1 else 0.2)
            require(int(r["K"]) == family and int(r.get("k", r.get("trial"))) == k, "design")
            if v == 30:
                require(r["candidate"] == names[h], "policy mismatch")
            else:
                require(names[h] == "HumanSim", "candidate mismatch")
            primary, alternate, improvements = [], [], []
            for j, prefix in [(0, "Brier"), (dim, "MAE_pp")]:
                diff = loss[h, :, j] - loss[m, :, j]
                base = loss[m, :, j].mean()
                hi, alt, wins, p, alpha = bounds(diff, sums[index, :, j], k, family, share)
                close(alpha, r["alpha"], "alpha")
                if v == 30:
                    b = prefix + "_"
                    expected = [b + t for t in ("comparison", "delta", "hi", "wins", "sign_adj")]
                    close(alt, r[b + "full_hi"], "alternative upper limit")
                    close(loss[h, :, j].mean(), r[b + "candidate"], "candidate loss")
                else:
                    b, key = ("B_", "Brier") if j == 0 else ("M_", "abs_pp")
                    expected = [key, "d_" + key, b + "robust_hi", b + "wins", b + "sign_p_adj"]
                for key, value in zip(expected, [base, diff.mean(), hi, wins, p]):
                    close(value, r[key], f"{label} {key}")
                primary.append(hi < 0 and p < alpha)
                alternate.append(alt < 0 and p < alpha)
                improvements.append(-100 * diff.mean() / base)
            require(all(primary) == (r["joint"] == "True"), f"joint decision {label}")
            if v == 30:
                require(all(alternate) == (r["full_joint"] == "True"), "alternative decision")
                require(all(primary + alternate) == (r["robust"] == "True"), "robust decision")
            outputs.append((v, year, domain, str(names[m]), *improvements, all(primary + alternate)))
    require(all(model == "HumanSim" for model, _ in lookup), "unaccounted comparisons")
    return outputs


def brfss_counts(tables):
    """Count matched county contrasts. Multiple policies reuse the same survey wave."""
    counts = defaultdict(lambda: np.zeros(5, int))
    for version in [25, 26, 28, 30]:
        rows = tables[f"brfss_{version}.csv"]
        references = {r["comparison"].rsplit("_", 1)[0] for r in rows if r["eligible"] == "True"}
        for r in rows:
            if r["domain"] != "county":
                continue
            if version == 25:
                ref, _, suffix = r["comparison"].rpartition("_")
                fixed = r["candidate"] == "HumanSim" and r["eligible"] == "True"
                tuned = r["candidate"] == "HumanSim_tuned" and ref in references and suffix == "tuned"
                if not (fixed or tuned):
                    continue
            else:
                if r["eligible"] != "True":
                    continue
                ref = r["reference"]

            def decision(prefix):
                return (max(float(r[prefix + h]) for h in ("_hi", "_full_hi")) < 0
                        and int(r[prefix + "_wins"]) >= int(r["sign_min"])
                        and float(r[prefix + "_sign_adj"]) < float(r["alpha"]))

            bp, mp = decision("Brier"), decision("MAE_pp")
            counts[ref] += [1, float(r["Brier_delta"]) < 0, bp, float(r["MAE_pp_delta"]) < 0, bp and mp]
    return counts


def verify(root):
    root = Path(root)
    for line in (root / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        require(Path(name).name == name, "invalid path")
        require(hashlib.sha256((root / name).read_bytes()).hexdigest() == digest, f"checksum {name}")
    tables = {f.name: load_table(f) for f in sorted(root.glob("*.csv"))}
    for name, rows in tables.items():
        if name.startswith("brfss"):
            for r in rows:
                for metric in ("Brier_", "MAE_pp_"):
                    a, b = (float(r[metric + k]) for k in ("candidate", "comparison"))
                    close(a - b, r[metric + "delta"], "delta")
                    close(100 * (1 - a / b), r[metric + "pct"], "percent")
        else:
            base = {}
            for r in rows:
                key = (r["year"], r.get("domain", "county"))
                for metric in ["Brier", "abs_pp"]:
                    value = float(r[metric]) + float(r["d_" + metric])
                    close(value, base.setdefault((key, metric), value), "ACS implied candidate score")
    output = []
    for v, (years, _, _) in DESIGNS.items():
        name = f"acs_{max(v, 21)}.csv" if v < 30 else "brfss_30.csv"
        for y in years:
            output.extend(replay(root, v, y, tables[name]))
    require(len(output) == 320, "unexpected replay count")
    return sum(map(len, tables.values())), output, brfss_counts(tables)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--all", action="store_true", help="Print all replayed comparisons")
    args = parser.parse_args()
    total, rows, counts = verify(args.results)
    print(f"{total} score rows checked. {len(rows)} paired decisions recomputed.")
    print("Version / year / domain / comparator / Brier reduction / MAE reduction / joint pass")
    for v, year, domain, name, b, m, ok in rows:
        if args.all or name in ("RakingLogit", "PLACES_MRP_rate", "FayHerriot_rate",
                                 "RakingLogit_rate", "RakingLogit_fixed", "RakingLogit_tuned"):
            print(f"V{v} {year} {domain} {name} {b:.2f}% {m:.2f}% {ok}")
    print("BRFSS: contrasts, Brier lower, Brier passed, MAE lower, both passed")
    for name, count in counts.items():
        print(name, *count)


if __name__ == "__main__":
    main()
