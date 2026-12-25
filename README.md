# HumanSim

[![Verify](https://github.com/ReviveCoding/HumanSim/actions/workflows/check.yml/badge.svg)](https://github.com/ReviveCoding/HumanSim/actions/workflows/check.yml)
[Release v2.0.0](https://github.com/ReviveCoding/HumanSim/releases/tag/v2.0.0) · [Model and data](docs/methods.md) · [Statistical checks](docs/evidence.md)

HumanSim estimates the probability that a person gives a particular survey answer and the share of a county that gives that answer. It fits a regularized response model, estimates changes in county rates after adjusting for shifts in population composition, and updates predictions from a separate calibration sample.

On the 2017 and 2019 American Community Survey (ACS) samples, HumanSim V19 reduced individual Brier loss by 2.56% and 2.84% and county rate mean absolute error (MAE) by 20.76% and 22.16% relative to raking-weighted logistic regression. Both endpoints passed the paired, multiplicity-adjusted tests in each year.

| ACS year | Evaluation records | Brier, raked logit | Brier, HumanSim | County MAE, raked logit | County MAE, HumanSim |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2017 | 1,170,741 | 0.0866341 | 0.0844127 | 1.59913 pp | 1.26713 pp |
| 2019 | 1,197,388 | 0.0859950 | 0.0835513 | 1.75444 pp | 1.36560 pp |

The two samples covered 412 counties in 43 states and six binary outcomes. Each method had the same permitted information, calibration households and calibration procedure. The evaluation uses equal state weights. The target is the weighted proportion with a recorded outcome among evaluation respondents. The absolute reductions were 0.332 and 0.389 percentage points (pp).

Raking-weighted logistic regression was one of ten prespecified baselines. We selected it for emphasis after reviewing the results. The original comparison family included two additional controls. The broader criterion of superiority to every baseline was unmet. For example, LightGBM had lower county MAE than HumanSim in both years. [All ACS comparisons](results/acs_21.csv)

## Run from a checkout or the release ZIP

Use Python 3.10 or later. From the repository root, run the following in a virtual environment.

```bash
python -m pip install .
python -m humansim.demo
python -m humansim.audit
python -m unittest discover -s tests -v
```

The demo fits both models using synthetic data. The audit checks 1,309 aggregate score rows and recomputes 320 paired decisions from state losses and replicate moments. Add `--all` to print every replayed comparison. All four commands work without survey microdata. After installation, the demo and audit run offline.

## What transferred to other surveys?

| Study | Evaluation | Finding |
| --- | --- | --- |
| V19 | ACS 2017 and 2019 | Joint improvement over raked logit under shared calibration in both years. |
| V23 | ACS 2006 and 2007 | In a secondary analysis, county-by-age MAE fell 9.62% and 9.22% versus a calibrated PLACES-style MRP implementation. Brier loss fell 2.25% and 2.31%. The county-wide test failed. |
| V30 | BRFSS 2001 and 2002 | Both point estimates favored HumanSim over raked logit under fixed and model-specific calibration. None of those four contrasts met the joint significance criterion. |

The later BRFSS studies tested more demanding calibration and variance conditions. Across V25, V26, V28 and V30, both errors were lower than raked logit in 24 of 24 matched county comparisons. Brier passed both variance checks in 21. No comparison against raked logit passed both endpoints. Several conditions use the same survey wave. [Comparison definitions and results](docs/evidence.md)

## Implementation

- [V19](humansim/model.py) contains the historical fit, raking comparator, county adjustment and common calibration.
- [Extensions](humansim/extensions.py) provide the V23 profile and rate objectives, bounded probability alignment and V30 three-period residual correction.
- [Statistical replay](humansim/audit.py) checks the archived comparisons using the original trial indices, multiplicity budgets and variance rules.

The package version is 2.0.0. V19, V23 and V30 label distinct research experiments. The public implementation covers the V19 model and selected later components. Full survey extraction, fitting every comparator and constructing all replicate weights require the original research pipelines. This repository distributes aggregate evaluation statistics and synthetic examples only.

## Sources

- U.S. Census Bureau, [ACS Public Use Microdata Sample](https://www.census.gov/programs-surveys/acs/microdata.html) and [2019 PUMS accuracy and replicate weights](https://www2.census.gov/programs-surveys/acs/tech_docs/pums/accuracy/2019AccuracyPUMS.pdf).
- CDC, [BRFSS annual data](https://www.cdc.gov/brfss/annual_data/annual_data.htm), [survey weighting](https://archive.cdc.gov/www_cdc_gov/brfss/about/about_brfss.htm) and [PLACES methodology](https://www.cdc.gov/places/methodology/).

The agency links identify the data and methods. The performance estimates come from the HumanSim experiments. The PLACES-style comparator is a research implementation with a common survey roster. These comparisons do not evaluate the CDC's published estimates.
