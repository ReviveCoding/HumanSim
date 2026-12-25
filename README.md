# HumanSim

[![Verify](https://github.com/ReviveCoding/HumanSim/actions/workflows/check.yml/badge.svg)](https://github.com/ReviveCoding/HumanSim/actions/workflows/check.yml)
[Research brief (2-page PDF)](docs/HumanSim_Research_Brief.pdf) · [Technical report (PDF)](docs/HumanSim_Technical_Report.pdf) · [LaTeX source](docs/HumanSim_Technical_Report.tex) · [Release v2.0.0](https://github.com/ReviveCoding/HumanSim/releases/tag/v2.0.0) · [Model and data](docs/methods.md) · [Statistical checks](docs/evidence.md)

HumanSim estimates the probability of a survey response for each person and the share of respondents in a county who give that answer. It accounts for changes in population composition and calibrates its predictions on a separate sample of households.

## American Community Survey (ACS), 2017 and 2019

Compared with raking-weighted logistic regression, HumanSim V19 reduced county mean absolute error (MAE) by 20.76% in 2017 and 22.16% in 2019. Individual Brier loss fell by 2.56% and 2.84%, respectively. Both reductions were statistically significant in each year after adjustment for multiple comparisons.

| ACS year | Evaluation records | Brier, raked logit | Brier, HumanSim | County MAE, raked logit | County MAE, HumanSim |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2017 | 1,170,741 | 0.0866341 | 0.0844127 | 1.59913 pp | 1.26713 pp |
| 2019 | 1,197,388 | 0.0859950 | 0.0835513 | 1.75444 pp | 1.36560 pp |

In absolute terms, county MAE fell by 0.332 and 0.389 percentage points (pp). HumanSim reduced county MAE in 39 of 43 states in 2017 and 40 of 43 in 2019. It reduced Brier loss in 42 and 43 states, respectively.

After adjustment for multiple comparisons, HumanSim had significantly lower errors on both measures than five of the 12 models tested in 2019. County MAE fell by 12.84% relative to XGBoost, 17.72% relative to CatBoost and 24.09% relative to TabPFN.

The two samples covered 2,368,129 evaluation records, six binary outcomes and 412 counties. Both methods used the same calibration households and procedure, with access to the same predictors. The study weighted counties equally within each state and states equally overall. The geography available in the public files limits coverage of small and rural counties.

Raked logit was one of ten prespecified baselines. We chose to highlight it after reviewing the results. The tests accounted for all ten baselines and two additional controls. LightGBM had lower county MAE than HumanSim in both years. Computing budgets varied, and V19 used a common calibration procedure without separate tuning for each model. [All comparisons](results/acs_21.csv) · [Statistical protocol](docs/evidence.md)

## Run from a checkout or the release ZIP

Use Python 3.10 or later. From the repository root, run the following in a virtual environment.

```bash
python -m pip install .
python -m humansim.demo
python -m humansim.audit
python -m unittest discover -s tests -v
```

The demo fits both models using synthetic data. The audit checks 1,309 aggregate score rows and recomputes 320 paired decisions from state losses and replicate moments. Add `--all` to print every replayed comparison. All four commands work without survey microdata. After installation, the demo and audit run offline.

## Why the two errors can move differently

For one county and one question, let $p_i$ be a predicted probability, $y_i$ the recorded binary answer and $e_i=p_i-y_i$. Normalize the survey weights $w_i$ to sum to one. The weighted mean error $\bar e$ is the predicted share minus the observed share of evaluation respondents who gave the target answer.

$$
\underbrace{\sum_i w_i e_i^2}_{\text{Brier loss}} =
\underbrace{\bar e^2}_{\text{squared rate error}} +
\underbrace{\sum_i w_i(e_i-\bar e)^2}_{\text{within-county residual variance}}.
$$

Reducing the last term alone improves Brier loss. County MAE depends on $|\bar e|$, so we test it separately.

In the 2017 and 2019 ACS comparisons with raked logit, lower within-county residual variance accounted for 91.14% and 91.54% of the Brier reduction. The remaining reduction came from smaller squared county errors. [Appendix C](docs/HumanSim_Technical_Report.pdf#page=15) derives these shares from archived county-by-item scores. The public state averages alone cannot recover them.

[Section 6](docs/HumanSim_Technical_Report.pdf#page=8) gives a three-person example in which matching the true rate increases Brier loss. Appendix B proves when a weighted projection guarantees an improvement.

### Estimation and calibration

V19 fits a logistic model with demographic interactions and state and county effects. Positive quadratic penalties on every coefficient make the objective strictly convex, with a unique minimizer for a fixed design. The numerical fit approximates that solution.

To separate local changes from changes in population composition, V19 evaluates the same model on each year's mix of respondents. It uses covariance across questions to shrink noisy county estimates. The historical correction is capped at 4.5 pp in either direction before current-year calibration.

V23's [alignment function](humansim/extensions.py) adjusts probabilities to a specified county mean without reversing the order of respondents. The map $p\mapsto p+d\,p(1-p)$ has nonnegative derivative $1+d(1-2p)$ for $|d|\leq1$ and $p\in[0,1]$. If the mean still misses the target, a common convex combination with zero or one closes the gap to numerical precision. This preserves probability bounds and weak order. Accuracy still depends on the chosen target.

V30 uses three years of residuals to estimate persistence separately for state means and county deviations. It excludes the target state when estimating persistence. The gain $3\rho/(1+2\rho)$ rises from zero to one as the clipped persistence estimate $\rho$ increases from zero to one.

[Model equations and array definitions](docs/methods.md)

## Other survey samples

### ACS 2021, individual prediction

V21 scored 0.0860979 on Brier loss across 1,211,878 evaluation records, significantly below all ten baselines that used the same procedure to learn a mean correction. The closest baseline was LightGBM at 0.0862326. The relative reduction was 0.156%, with lower loss in 41 of 43 states.

V21 also had lower county MAE in all ten comparisons, but none of those differences was statistically significant. A separate ensemble of the ten baselines achieved 1.17095 pp versus 1.17671 pp for V21. The [2021 results](results/acs_21.csv) mark the ten matched methods with the suffix `_rate`.

### ACS 2010 and 2011, matched county estimates

V22 reduced Brier loss significantly against nine of ten matched methods in each year. Relative to raked logit, county MAE fell by 0.01757 pp in 2010 and 0.02414 pp in 2011, with improvements in 22 of 44 states each year. No matched method showed a significant reduction on both outcomes in both waves. [Paired results](docs/HumanSim_Technical_Report.pdf#page=18) · [Score table](results/acs_23.csv)

### ACS 2006 and 2007, rates within age groups

[Fitted V23 mixture and inference](docs/v23-weights.md) · [Download weights](https://github.com/ReviveCoding/HumanSim/releases/download/weights-v23-acs/humansim-v23.npz) · [Release notes and checksums](https://github.com/ReviveCoding/HumanSim/releases/tag/weights-v23-acs)

The V23 study covered 1,872,138 evaluation records in 44 states. A secondary analysis gave equal weight to three age groups within each county. Brier loss and age-specific MAE both fell significantly against each calibrated comparator below in both years.

| Comparator | Brier reduction 2006 | Brier reduction 2007 | Age MAE reduction 2006 | Age MAE reduction 2007 |
| --- | ---: | ---: | ---: | ---: |
| PLACES-style MRP | 2.25% | 2.31% | 9.62% | 9.22% |
| Fay–Herriot with a logistic profile model | 2.27% | 2.34% | 9.17% | 9.28% |
| Raking-weighted logistic regression | 2.18% | 2.20% | 7.93% | 7.43% |

Against PLACES-style multilevel regression and poststratification (MRP), both reductions remained significant when we omitted each state in turn. The primary county-wide MAE differences were inconclusive. Opposite errors across age groups can cancel in the county total. [Primary and secondary results](results/acs_23.csv)

### Behavioral Risk Factor Surveillance System (BRFSS), eight survey years

V25, V26, V28 and V30 tested each of ten baselines under 24 matched combinations of year, input set and calibration policy. The counts include repeated comparisons on the same survey samples.

| Comparator set | Lower Brier loss | Significant Brier reduction | Lower county MAE | Both reductions significant |
| --- | ---: | ---: | ---: | ---: |
| Raked logit | 24/24 | 21/24 | 24/24 | 0/24 |
| All ten baselines, including raked logit | 240/240 | 189/240 | 227/240 | 5/240 |

We counted a reduction as significant only when both variance procedures and the paired sign test met their thresholds. All five joint results came from comparisons with the same language-model persona baseline.

In [V30](results/brfss_30.csv), models trained on later survey years were evaluated on 2001 and 2002 data. Neither fixed nor model-specific calibration established a joint advantage over raked logit. This was a retrospective transfer test.

[How the comparisons were counted](docs/evidence.md)

## Implementation

- [V19](humansim/model.py) contains the historical fit, raking comparator, county adjustment and common calibration.
- [Extensions](humansim/extensions.py) provide the V23 profile and rate objectives, bounded probability alignment and V30 three-period residual correction.
- [Statistical replay](humansim/audit.py) checks the archived comparisons using the original trial indices, multiplicity budgets and variance rules.

Version 2.0.0 is the software release. V19 through V30 identify research experiments on different samples. Rebuilding the surveys, fitting every baseline and generating the replicate weights require the original research pipelines. The public files include aggregate results, synthetic examples and the fitted V23 combination parameters.

## Sources

- U.S. Census Bureau, [ACS Public Use Microdata Sample](https://www.census.gov/programs-surveys/acs/microdata.html) and [2019 PUMS accuracy and replicate weights](https://www2.census.gov/programs-surveys/acs/tech_docs/pums/accuracy/2019AccuracyPUMS.pdf).
- CDC, [BRFSS annual data](https://www.cdc.gov/brfss/annual_data/annual_data.htm), [survey weighting](https://archive.cdc.gov/www_cdc_gov/brfss/about/about_brfss.htm) and [PLACES methodology](https://www.cdc.gov/places/methodology/).

The PLACES-style comparator used a common survey roster. The reported differences describe our implementation and do not measure performance against official CDC estimates.
