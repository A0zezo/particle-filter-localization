"""A particle filter for 1-D tracking: predict, weight by the measurement, resample when the weights collapse.

The particles carry a distribution, not a single guess. Each step pushes every particle through the motion
model, weights it by how well it explains the observation, and estimates the mean of the weighted cloud.
When the effective sample size drops below a threshold, systematic resampling replaces the cloud with a
sample drawn in proportion to the weights, which is what stops one particle from owning all the mass.
"""
from __future__ import annotations

import math
import random


def normalize(weights):
    values = [float(weight) for weight in weights]
    if not values:
        raise ValueError("no weights")
    if any(weight < 0 for weight in values):
        raise ValueError("weights must be non-negative")
    total = sum(values)
    if total <= 0:
        raise ValueError("weights must not all be zero")
    return [value / total for value in values]


def ess(weights) -> float:
    values = normalize(weights)
    return 1.0 / sum(value * value for value in values)


def systematic_resample(particles, weights, rng):
    values = normalize(weights)
    count = len(particles)
    if count == 0:
        raise ValueError("no particles")
    step = 1.0 / count
    start = rng.random() * step
    points = [start + index * step for index in range(count)]
    out = []
    cumulative = values[0]
    index = 0
    for point in points:
        while point > cumulative and index < count - 1:
            index += 1
            cumulative += values[index]
        out.append(particles[index])
    return out


def filter_1d(observations, controls=None, particle_count: int = 500, motion_sd: float = 0.5,
              obs_sd: float = 1.0, resample_threshold: float = 0.5, seed: int = 0):
    if particle_count < 1:
        raise ValueError("particle_count must be at least 1")
    if obs_sd <= 0 or motion_sd < 0:
        raise ValueError("obs_sd must be positive and motion_sd non-negative")
    if not 0 < resample_threshold <= 1:
        raise ValueError("resample_threshold must be in (0, 1]")
    steps = len(observations)
    if controls is None:
        controls = [0.0] * steps
    if len(controls) != steps:
        raise ValueError("one control per observation")
    rng = random.Random(seed)
    particles = [rng.gauss(0.0, 10.0) for _ in range(particle_count)]
    estimates = []
    ess_history = []
    resamples = 0
    for step in range(steps):
        control = controls[step]
        particles = [particle + control + rng.gauss(0.0, motion_sd) for particle in particles]
        observation = observations[step]
        weights = [math.exp(-0.5 * ((observation - particle) / obs_sd) ** 2) for particle in particles]
        total = sum(weights)
        if total <= 0:
            weights = [1.0] * particle_count
        else:
            weights = [weight / total for weight in weights]
        current_ess = 1.0 / sum(weight * weight for weight in weights)
        ess_history.append(current_ess)
        estimates.append(sum(weight * particle for weight, particle in zip(weights, particles)))
        if current_ess < resample_threshold * particle_count:
            particles = systematic_resample(particles, weights, rng)
            resamples += 1
    return {
        "estimates": estimates,
        "ess": ess_history,
        "resamples": resamples,
        "particle_count": particle_count,
    }
