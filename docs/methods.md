# Model and data

## V19 inputs

Use annual counts grouped by county and profile. Align all arrays to the same county and profile order. Retain zero-mass cells in the grid. The reference study used 832 profiles and six complete binary fields per person.

| Variable | Shape | Meaning |
| --- | --- | --- |
| `history` | T × C × P × (2 + J) | Annual historical sufficient statistics for T years, C counties, P profiles and J items |
| `profiles` | P × 4 | Zero-based age, sex, race and origin, education codes with 13, 2, 8, 4 levels |
| `states` | C | State label of each county |
| `years` | T | At least two increasing historical years before the evaluation year |
| `cal` | C × P × (2 + J) | Current calibration statistics on separate households |
| `roster` | C × P | Current evaluation weight totals, with outcomes withheld |

Within a historical year divide each respondent's main weight by its annual mean. Store the sum of weights, sum of squared weights and weighted count of positive responses for each item, in that order. Square each weight before summing. Use current main weights for calibration and the roster. Choose complete outcomes or construct a separate grid for each response universe. Missing answers cannot be counted as negative answers.

```python
from humansim import fit, calibrate, aggregate
from humansim.demo import survey

profiles, states, history, cal, evaluation = survey()
roster = evaluation[..., 0]
q = fit(history, profiles, states, [1, 2, 3], 4)
raked = fit(history, profiles, states, [1, 2, 3], 4, target=roster)
p = calibrate(q, cal, states)
baseline = calibrate(raked, cal, states)
county_rates = aggregate(roster, p)
```

Each probability has shape C × P × J. A respondent receives the prediction for their county and profile. The released main-weight API assumes positive total weight in each county. The replicate variance calculation is a separate replay of aggregate results.

## Profile model

For each item, the historical design includes demographic effects through order four, varying state and county effects, and selected regional interactions. A year's observations enter the fit with multiplier $0.78^{y-1-t}$ for evaluation year $y$ and training year $t$. With weighted positive counts $v_i$, masses $w_i$ and logits $z_i = x_i^T b$, the objective is

$$
L(b)=\sum_i [w_i\log(1+\exp z_i)-v_i z_i]+\frac12\sum_k\lambda_k b_k^2.
$$

The implementation indexes mutually exclusive categories within each block and applies damped Newton updates. Each coefficient has a positive penalty. The comparator uses iterative proportional fitting on state demographic margins and county totals before fitting a main-effects logistic model. A marginal category without historical support is pooled for weight fitting only.

## County innovations and calibration

For each historical year compute the observed county rate minus the prediction averaged over that year's profile mix. Remove the annual population-weighted mean residual $r_t$. Let $d_c$ be the latest centered residual minus the mean of earlier centered residuals. Let $V_c$ approximate the sampling variance of that difference. The code estimates a cross-item covariance $C$ after subtracting noise and shrinking off-diagonal elements. It adds the following shift to the latest historical profile-weighted mean.

$$
\mathrm{clip}\left(0.70 C(C+V_c+10^{-8}I)^{-1}d_c + r_T+0.15(r_T-r_{T-1}),-0.045,0.045\right)
$$

A county intercept solves for the new mean on the probability scale. This shift is an empirical estimate. Historical residuals share data with the profile fit.

Both estimators use the same current-period adjustment. Each state receives a regularized logit intercept and slope centered on zero and one. County corrections shrink toward zero using the ratio of estimated between-county variance to total variance. A weighted average of the final probabilities defines the predicted rate.

## Later components

V23 uses separate development households to estimate convex profile and rate mixtures. Given an individual residual Gram matrix $G$, a county residual matrix $E$, and county weights $W$ normalized equally within and across states, `profile_weights` minimizes

$$
b^T(G + E^T W E + 10^{-5}I)b, \qquad b\geq0, \quad \sum_j b_j=1.
$$

The Gram matrix is the weighted sum of outer products of per-person prediction errors, normalized to total weight one. The rate objective combines the mean and root mean square of state risks, using smoothed absolute errors in percentage points and a penalty toward uniform weights. The `align` function maps a probability grid to a requested county mean. Its first step adds $d p(1-p)$ with $|d|\leq 1$. Its derivative $1+d(1-2p)$ is nonnegative on [0, 1]. A convex combination with the nearer required boundary closes any remaining mean gap while preserving weak order.

V30's `adaptive_shift` expects residuals with shape 3 × items × models × counties, signed as observed minus predicted. It centers each year, separates state means from within-state variation, and estimates persistence from cross-year products with the target state excluded from moment estimation. For each component, it averages the item-specific and pooled clipped correlations and uses $3\rho/(1+2\rho)$ to shrink the three-year mean. The function returns an additive rate correction. The calling pipeline supplies prior residuals and applies any current calibration. The V23 and V30 modules expose these numerical operations independently of the historical feature builders.
