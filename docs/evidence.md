# Reading the evidence

## Scope of the estimates

The individual loss is the weighted average of $(p_i-y_i)^2$ for a binary item. County rate MAE is $100$ times the absolute difference between weighted predicted and recorded proportions, averaged across cells. Within each state, counties receive equal weight. States receive equal weight in the final comparison. An age analysis gives equal weight to the three bands 18–44, 45–64 and 65+ within a county. Opposite errors across bands can cancel in the county total.

For a fixed item and county with weights normalized to sum to one, write $e_i=p_i-y_i$ and $\bar e=\sum_i w_i e_i$. Then

$$
\sum_i w_i e_i^2=\bar e^2+\sum_i w_i(e_i-\bar e)^2.
$$

Expanding the square gives the identity because the centered residuals sum to zero under the same weights. The second term can fall even when the absolute rate error increases. This is why each endpoint has a separate test.

### ACS V19

The two evaluation samples contain 2,368,129 records. V19 fit 2012–2016 ACS records for 2017 and added 2018 records for 2019. All 2017 households were excluded from the second fit. Within each target year, a household-level hash assigned five of 25 buckets to calibration. Calibration contained 294,037 and 297,458 people. The recorded binary items were DEAR, HINS1, HINS3, HINS4, LANX and NATIVITY. Released survey records may contain edited or imputed responses.

The sample covers adults with positive main weights in eligible counties where the PUMA geography allowed a complete county mapping. New Jersey was excluded owing to earlier development work. The geographic restriction limits generalization to rural and small counties. Both years share training data and geography. Their test probabilities should not be multiplied.

| Comparison against raked logit | 2017 | 2019 |
| --- | ---: | ---: |
| States with lower Brier | 42/43 | 43/43 |
| States with lower county MAE | 39/43 | 40/43 |
| Simultaneous upper bound, Brier difference | −0.000931 | −0.001319 |
| Simultaneous upper bound, MAE difference (pp) | −0.0224 | −0.1438 |
| Both endpoints still passing after omitting one state | 41/43 | 43/43 |

The comparator was highlighted retrospectively. The simultaneous intervals cover all 12 original contrasts within the trial under the stated assumptions. Shared calibration refers to common access to covariates, the calibration sample and adjustment function. Compute budgets, pretraining and tuning effort varied. A full reoptimization of each model's calibration strength was outside this experiment.

### ACS V23

Separate 2005 households supported base-model training and mixture development. Evaluation used 929,695 records in 2006 and 942,443 in 2007 across 44 states. The six outcomes were MAR, ESR, SCH, SSP, LANX and NATIVITY. A comparator ending in `_rate` had access to the rate adjustment. The primary endpoint was county-wide MAE. The following age-specific comparisons are secondary. Positive percentages denote relative error reductions, computed before rounding.

| Matched method | 2006 Brier | 2007 Brier | 2006 age MAE | 2007 age MAE | Both endpoints passed in both years, county-wide |
| --- | ---: | ---: | ---: | ---: | --- |
| PLACES-style MRP | 2.25% | 2.31% | 9.62% | 9.22% | No |
| Fay–Herriot with a logistic profile model | 2.27% | 2.34% | 9.17% | 9.28% | No |
| Raking-weighted logistic regression | 2.18% | 2.20% | 7.93% | 7.43% | No |

For these three matched methods the age-specific comparison passed both endpoints in both years. Under the PLACES-style comparison, age MAE fell from 2.09712 to 1.89537 pp and from 2.16688 to 1.96706 pp. County-wide differences were −0.07377 and −0.09122 pp, with simultaneous upper bounds above zero.

### BRFSS V25 through V30

| Study | Survey years | Input settings | Matched county contrasts per method |
| --- | --- | --- | ---: |
| V25 | 2009, 2010 | Demographics and geography | 4 |
| V26 | 2011, 2012 | D and X | 8 |
| V28 | 2003, 2004 | D and X | 8 |
| V30 | 2001, 2002 | D | 4 |

D includes demographics, geographic context and a historical poverty measure. X also permits income, physical and mental health days and BMI categories. Each setting has fixed and model-specific calibration. For V25, use eligible matched rows for the fixed policy and compare the tuned candidate with the corresponding tuned baseline. In later tables use eligible rows. Filtering to the county domain gives 24 contrasts per method, with eight survey years. Counts describe repeated conditions on overlapping data.

V30 transferred models developed on later years to earlier BRFSS surveys. The correction used 2008–2010 residuals and the evaluation used held-out 2001–2002 responses across 110 counties in 43 jurisdictions. The 107,264 evaluation assignments cover 12 items with varying valid response counts. The experiment measures retrospective transfer. It does not establish prospective performance. Raked logit had higher observed losses in all four matched comparisons. Brier passed both variance tests in the two 2002 conditions. The rate comparison passed neither year under the joint criterion.

## Recomputing decisions

Run `python -m humansim.audit --all` from the repository root. The CSV files preserve the original scores and decision fields across all comparators. In ACS tables, `Brier` and `abs_pp` refer to the comparator and each `d_` column gives HumanSim minus comparator. BRFSS tables store both levels and the signed differences. Positive percent reductions are relative to the comparator. The release includes the following aggregate material.

| Files | Rows or decisions | What the audit checks |
| --- | ---: | --- |
| [acs_21.csv](../results/acs_21.csv), [acs_23.csv](../results/acs_23.csv) | 237 rows | Consistency of implied HumanSim scores for V19, V21, V22 and V23 |
| [brfss_25.csv](../results/brfss_25.csv), [brfss_26.csv](../results/brfss_26.csv), [brfss_28.csv](../results/brfss_28.csv), [brfss_30.csv](../results/brfss_30.csv) | 1,072 rows | Absolute and relative differences across all reported conditions |
| V19, V23 and V30 NPZ pairs | 24 + 120 + 176 decisions | Recompute both endpoint contrasts, multiplicity adjustments, sign counts and joint decisions |

The NPZ archives contain method names, comparator and candidate indices, jurisdiction-level point losses and replicate sums of squares. The last dimension indexes Brier, county MAE and, where available, age MAE. There are no person-level rows. The replay starts from aggregate moments. It cannot reconstruct original answers, refit the models, generate new replicate weights or reproduce every leave-one-state-out statistic.

For $n$ jurisdictions, use the vector of paired loss differences $d_s$, the sample standard deviation divided by $\sqrt n$ and the number of strict wins $d_s<0$. The one-sided sign probability is the upper binomial tail with success probability 0.5. Multiply it by $2K$, where $K$ is the family size. For trial $k$, assign $\alpha=0.005a/[k(k+1)]$ and use a Student critical value with $n-1$ degrees of freedom and tail probability $\alpha/(4K)$.

| Study | Trial indices | K | Share a |
| --- | --- | ---: | --- |
| V19 | 6, 7 | 12 | 1 |
| V23 | 11, 12 | 30 | 0.8 county, 0.2 age |
| V30 | 19, 20 | 88 | 0.8 county, 0.2 age |

For each replicate departure matrix $D$ with rows indexed by replicate and columns by jurisdiction, store $A=\sum_r(\sum_s D_{rs})^2$ and $B=\sum_{rs}D_{rs}^2$. The code in [summarize_replicates](../humansim/audit.py) defines the ordering.

- ACS uses the larger of the state standard error and $\sqrt{4\max(A,B)/80}/n$ from 80 successive difference replicates.
- V30 stores the two moments for 160 full-amplitude departures, 160 half-amplitude departures and the full departures centered within jurisdiction. The primary standard error takes the maximum of the state estimate, the centered estimate with divisor 159 and twice the half-amplitude estimate with divisor 160. The alternative uses the state estimate and uncentered full-amplitude moments with divisor 160. In each case take the larger moment, divide by its divisor, take the square root and divide by $n$ before any amplitude adjustment.

Each endpoint requires a negative simultaneous upper limit and an adjusted sign probability below its budget. V30 requires both variance procedures. This inference conditions on the historical fit and roster, relies on the geographic dependence assumptions and uses approximate variance estimates. Shared shocks and dependence introduced by common calibration can affect coverage. The checks preserve the historical decisions without treating the published comparisons as a new test.
