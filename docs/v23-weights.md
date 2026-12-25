# Fitted ACS mixture for 2006 and 2007

The [V23 weights](https://github.com/ReviveCoding/HumanSim/releases) implement the final combination of 13 calibrated predictors. The six items share the same input schema. Each has its own profile coefficients, county and state coefficients and year-specific historical offsets. The file contains model parameters, public county codes and axis names. It excludes survey responses and the upstream estimators.

## Run the model

Save `humansim-v23.npz` in the repository root. Run these commands in a Python 3.12 environment.

```bash
python -m pip install -e .
python -m humansim.infer_v23 humansim-v23.npz --year 2006
python -m humansim.infer_v23 humansim-v23.npz --year 2007
```

Without input, the script checks the file digest and tests alignment on synthetic probabilities in 356 counties across 44 states. For a state of your own, supply an NPZ file with the following arrays.

| Key | Shape | Meaning |
|---|---|---|
| county | C | Integer county FIPS codes. Include all study counties in one state, once each. |
| mass | C × P | Nonnegative profile weights with a positive total in each county. Zero mass can pad unused profiles. |
| base | C × P × 6 × 13 | Calibrated probabilities in the item and model order stored under `items` and `models` in the weights file. |

```bash
python -m humansim.infer_v23 humansim-v23.npz --year 2007 --input state.npz --output fitted.npz
```

The output preserves county order. It contains profile probabilities and target rates. The script averages county rates equally to construct the state term. After alignment it checks each weighted mean against its target to an absolute tolerance of 1e-9.

## Check performance

Run `python -m humansim.audit --all` and compare the V23 rows with [the ACS results](../results/acs_23.csv). The county Brier scores were 0.097034 in 2006 and 0.096975 in 2007. County MAE was 1.33958 and 1.40442 percentage points. The county-wide MAE differences were inconclusive. The age-group analysis was secondary.

The audit uses archived statistics. A respondent-level rerun also requires the original ACS roster, calibration households, base scores, survey weights, replicate design and evaluation labels. The historical offsets apply only to these study years and counties.
