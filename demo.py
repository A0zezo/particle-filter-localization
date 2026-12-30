"""Track a moving object from noisy positions: particle counts against the raw measurement error."""
import math
import random
import time

from particles import filter_1d

rng = random.Random(1)
truth = 0.0
truths, observations, controls = [], [], []
for _ in range(200):
    truth += 1.0 + rng.gauss(0, 0.3)
    truths.append(truth)
    controls.append(1.0)
    observations.append(truth + rng.gauss(0, 1.5))

raw_rmse = math.sqrt(sum((o - t) ** 2 for o, t in zip(observations, truths)) / len(truths))
print(f"200 steps, motion noise 0.3, measurement noise 1.5")
print(f"  raw measurement RMSE {raw_rmse:.3f}")
print(f"  {'particles':>9} {'RMSE':>7} {'mean ESS':>9} {'resamples':>10} {'seconds':>8}")
for count in (50, 500, 2000):
    start = time.perf_counter()
    result = filter_1d(observations, controls, particle_count=count, motion_sd=0.3, obs_sd=1.5, seed=0)
    seconds = time.perf_counter() - start
    rmse = math.sqrt(sum((e - t) ** 2 for e, t in zip(result["estimates"], truths)) / len(truths))
    print(f"  {count:>9} {rmse:>7.3f} {sum(result['ess']) / len(result['ess']):>9.1f} {result['resamples']:>10} {seconds:>8.3f}")

print()
print("the same filter with a measurement model that is too confident (obs_sd 0.2 while the data is 1.5)")
result = filter_1d(observations, controls, particle_count=500, motion_sd=0.3, obs_sd=0.2, seed=0)
rmse = math.sqrt(sum((e - t) ** 2 for e, t in zip(result["estimates"], truths)) / len(truths))
print(f"  RMSE {rmse:.3f}, resamples {result['resamples']}, mean ESS {sum(result['ess']) / len(result['ess']):.1f}")

print()
print("first five steps at 500 particles")
result = filter_1d(observations, controls, particle_count=500, motion_sd=0.3, obs_sd=1.5, seed=0)
for index in range(5):
    print(f"  step {index}: truth {truths[index]:6.2f}  observation {observations[index]:6.2f}  estimate {result['estimates'][index]:6.2f}  ESS {result['ess'][index]:5.1f}")
