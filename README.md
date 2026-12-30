# particle-filter-localization

A particle filter for 1-D tracking: predict, weight by the measurement, resample when the weights collapse.
The particles carry a distribution rather than a single guess. Each step pushes every particle through the
motion model, weights it by how well it explains the observation, and reports the mean of the weighted
cloud. When the effective sample size falls below a threshold, systematic resampling replaces the cloud
with a sample drawn in proportion to the weights.

## Layout

```
particles/filter.py      normalize, ess, systematic_resample, filter_1d
tests/test_filter.py     filter against raw measurements, ESS bounds, resampling behaviour, seeds, errors
demo.py                  200 steps at three particle counts, plus a mis-specified noise model
```

## Run it

```
python3 -m pytest -q
python3 demo.py
```

## Real output

```
200 steps, motion noise 0.3, measurement noise 1.5
  raw measurement RMSE 1.473
  particles    RMSE  mean ESS  resamples  seconds
         50   0.803      38.0         19    0.006
        500   0.851     377.1         19    0.055
       2000   0.844    1514.8         20    0.219

the same filter with a measurement model that is too confident (obs_sd 0.2 while the data is 1.5)
  RMSE 0.896, resamples 166, mean ESS 91.2

first five steps at 500 particles
  step 0: truth   1.39  observation   3.56  estimate   3.45  ESS  98.1
  step 1: truth   2.41  observation   1.26  estimate   2.93  ESS 210.0
  step 2: truth   3.08  observation   3.13  estimate   3.66  ESS 448.4
  step 3: truth   3.77  observation   1.62  estimate   3.82  ESS 212.3
  step 4: truth   4.83  observation   5.03  estimate   4.89  ESS 478.7
```

Tests:

```
.......                                                                  [100%]
7 passed in 0.19s
```

## What the numbers say

- Raw measurements have RMSE 1.473 against the truth. The filter gets 0.803, 0.851 and 0.844 with 50, 500
  and 2000 particles. Fifty particles is already most of the win, and more particles do not help because
  the remaining error is the motion model's, not the sampling error.
- Mean effective sample size tracks the particle count (38 of 50, 377 of 500, 1515 of 2000), and resampling
  fires 19 or 20 times in 200 steps, which is about once every ten steps.
- A mis-specified measurement model (obs_sd 0.2 when the data is really 1.5) is visible in the diagnostics
  before it is visible in the error: 166 resamples instead of 19, mean ESS 91, RMSE 0.896. The filter
  survives but works much harder and trusts each measurement too much.
- Systematic resampling with weights `[0.9, 0.1, 0, ...]` over ten particles gives nine copies of the first
  and one of the second, deterministically, which is the property that makes it lower variance than
  multinomial resampling.

## Limits

- One-dimensional state. The same code generalises, but nothing here is vectorised, so a 6-D pose would be
  slow.
- Gaussian motion and measurement noise, with a fixed standard deviation per step. A real robot needs a
  motion model with heading and a sensor model that is not Gaussian.
- The proposal is the motion model itself. When the measurement is much more informative than the motion,
  that is exactly when particles die; an optimal or auxiliary proposal would help.
- No adaptive particle count, no KLD-sampling, no smoothing pass. The estimate is filtered, not smoothed.
- The initial cloud is a wide Gaussian around zero, which is a guess about where the object starts.
