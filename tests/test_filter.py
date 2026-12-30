import math
import random

import pytest

from particles import ess, filter_1d, normalize, systematic_resample


def simulate(steps=120, seed=1):
    rng = random.Random(seed)
    truth = 0.0
    observations = []
    controls = []
    truths = []
    for _ in range(steps):
        control = 1.0
        truth += control + rng.gauss(0, 0.3)
        truths.append(truth)
        controls.append(control)
        observations.append(truth + rng.gauss(0, 1.5))
    return truths, observations, controls


def test_filter_beats_the_raw_observations():
    truths, observations, controls = simulate()
    result = filter_1d(observations, controls, particle_count=400, motion_sd=0.3, obs_sd=1.5, seed=0)
    filtered = math.sqrt(sum((e - t) ** 2 for e, t in zip(result["estimates"], truths)) / len(truths))
    raw = math.sqrt(sum((o - t) ** 2 for o, t in zip(observations, truths)) / len(truths))
    assert filtered < raw


def test_weights_normalise_and_ess_bounds():
    weights = normalize([1, 1, 2])
    assert weights == pytest.approx([0.25, 0.25, 0.5])
    assert ess([1, 1, 1, 1]) == pytest.approx(4.0)
    assert ess([1, 0, 0, 0]) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        normalize([0, 0])
    with pytest.raises(ValueError):
        normalize([-1, 2])
    with pytest.raises(ValueError):
        normalize([])


def test_resampling_keeps_the_count_and_the_centre():
    rng = random.Random(0)
    particles = [float(index) for index in range(10)]
    weights = [0.1] * 10
    drawn = systematic_resample(particles, weights, rng)
    assert len(drawn) == 10
    assert abs(sum(drawn) / 10 - 4.5) < 1.0
    with pytest.raises(ValueError):
        systematic_resample([], [], rng)


def test_resampling_follows_the_weights():
    # with two particles systematic resampling can only split 2:0 or 1:1, so the check uses ten
    rng = random.Random(1)
    particles = [float(index) for index in range(10)]
    weights = [0.9, 0.1] + [0.0] * 8
    drawn = systematic_resample(particles, weights, rng)
    assert drawn.count(0.0) == 9
    assert drawn.count(1.0) == 1


def test_deterministic_with_a_seed():
    _, observations, controls = simulate(seed=2)
    first = filter_1d(observations, controls, seed=5)
    second = filter_1d(observations, controls, seed=5)
    assert first["estimates"] == second["estimates"]
    assert first["resamples"] == second["resamples"]


def test_resampling_happens_when_weights_collapse():
    _, observations, controls = simulate()
    strict = filter_1d(observations, controls, obs_sd=0.2, seed=3)
    loose = filter_1d(observations, controls, obs_sd=5.0, seed=3)
    assert strict["resamples"] > loose["resamples"]


def test_validation():
    with pytest.raises(ValueError):
        filter_1d([1.0], particle_count=0)
    with pytest.raises(ValueError):
        filter_1d([1.0], obs_sd=0)
    with pytest.raises(ValueError):
        filter_1d([1.0], resample_threshold=0)
    with pytest.raises(ValueError):
        filter_1d([1.0, 2.0], controls=[0.0])
