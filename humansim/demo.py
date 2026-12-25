"""Small end-to-end example on generated binary responses only."""

import numpy as np
from scipy.special import expit

from . import aggregate, calibrate, fit


def survey(seed=431):
    """Generate independent training, calibration and scoring draws."""
    rng = np.random.default_rng(seed)
    profiles = np.array([[a, s, r, e] for a in (0, 7, 12) for s in range(2)
                         for r in (1, 4) for e in (0, 3)])
    states = np.repeat(np.arange(4), 2)
    age, sex, origin, education = profiles.T
    base = np.stack([-2 + age / 8 + 0.15 * sex, 0.4 - 0.4 * origin + education / 4], axis=1)
    slope = rng.normal(0, 0.35, (len(states), 1, 2))
    logits = base[None] + slope * (age[None, :, None] / 6 - 1)

    def draw(n, t):
        mass = rng.integers(n, 2 * n, logits.shape[:2])
        successes = rng.binomial(mass[..., None], expit(logits + 0.03 * t))
        # Unit weights imply that the sums of weights and squared weights coincide.
        return np.concatenate([mass[..., None], mass[..., None], successes], axis=2)

    return profiles, states, np.stack([draw(24, t) for t in range(3)]), draw(8, 3), draw(32, 3)


def main():
    profiles, states, history, cal, evaluation = survey()
    mass = evaluation[..., 0]
    # The target population composition is known at prediction time.
    forecasts = {}
    for model, roster in [("HumanSim V19", None), ("RakingLogit", mass)]:
        raw = fit(history, profiles, states, [1, 2, 3], 4, target=roster)
        forecasts[model] = calibrate(raw, cal, states)

    observed = evaluation[..., 2:] / mass[..., None]
    print("Synthetic data only. Equal-sized groups of counties across states.")
    for model, p in forecasts.items():
        # Binary Y gives E[(p-Y)^2] = p^2 + (1-2p) E[Y] in each profile.
        brier = aggregate(mass, p**2 + (1 - 2 * p) * observed).mean()
        mae = 100 * np.abs(aggregate(mass, p - observed)).mean()
        print(f"{model:14s} Brier {brier:.6f}   county MAE {mae:.4f} pp")


if __name__ == "__main__":
    main()
