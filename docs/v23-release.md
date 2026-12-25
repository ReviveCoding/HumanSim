# HumanSim V23 mixture parameters

The [inference example](https://github.com/ReviveCoding/HumanSim/blob/main/docs/v23-weights.md) applies the final profile and rate coefficients and historical offsets to supplied base probabilities. The file covers six ACS outcomes in 2006 and 2007. It excludes individual records and the 13 upstream estimators.

Both synthetic checks cover 356 counties. Run `python -m humansim.audit --all` to verify the archived comparisons separately. The significant age-group findings were secondary. County-wide MAE differences remained inconclusive.
