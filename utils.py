#!/usr/bin/env python
# coding: utf-8
# src/ornl_growth/utils.py
from __future__ import annotations

import numpy as np
from typing import Iterable, Tuple, Optional
from scipy.stats import truncnorm
Array = np.ndarray
Bounds = Iterable[Tuple[float, float]]

num_layers = 10
layer_contrasts = np.array([
    -0.5421, -0.8343, -0.9456, -0.9314, -0.8330,
    -0.6805, -0.4948, -0.2904, -0.0772,  0.1381
])

def init_param_particles_uniform(Ne: int, rng: np.random.Generator,
                           bounds: Bounds = ((0.0005,0.15),(0.005,0.30),(0.0005,0.15),(0.005,0.30))
                           ) -> Array:
    """
    Sample a uniform prior over (k1,k2,k3,k4).
    Returns shape (Ne, 4).
    """
    lows, highs = zip(*bounds)
    ks = [rng.uniform(lo, hi, size=Ne) for lo, hi in zip(lows, highs)]
    return np.stack(ks, axis=1)

def init_param_particles_gaussian(Ne: int, rng: np.random.Generator,
                            means: Optional[Iterable[float]] = None,
                            stds: Optional[Iterable[float]] = None,
                            clip_bounds: Bounds = ((0.000,0.20),(0.00,0.30),(0.000,0.20),(0.00,0.40))#((0.0005,0.20),(0.005,0.30),(0.0005,0.20),(0.005,0.40))
                            ) -> Array:
    """
    Gaussian prior over (k1,k2,k3,k4) with clipping to valid ranges.
    Returns shape (Ne, 4).
    """
    if means is None: means = [0.01, 0.10, 0.01, 0.10]
    if stds  is None: stds  = [0.005, 0.02, 0.005, 0.02]

    particles = np.empty((Ne, 4), dtype=float)
    for d, (mu, sd, (lo, hi)) in enumerate(zip(means, stds, clip_bounds)):
        samples = rng.normal(mu, sd, size=Ne)
        particles[:, d] = np.clip(samples, lo, hi)
    return particles

def downsample_to_steps(arr, steps):
    if arr.shape[0] == steps:
        return arr
    idx = np.linspace(0, arr.shape[0] - 1, steps).astype(int)
    return arr[idx]
    

def gaussian_weights(y_pred, y_obs, obs_sigma):
    """
    y_pred shape: (Ne, 1) or (Ne,), y_obs scalar
    Returns normalized weights.
    """
    yp = np.reshape(y_pred, (-1,))
    rnorm = (yp - y_obs)**2 / (obs_sigma**2)
    w = np.exp(-0.5 * rnorm)
    w += 1e-300
    return w / w.sum()

def effective_sample_size(w):
    """ESS for a 1D normalized weight array."""
    w = np.asarray(w, dtype=float).ravel()
    s = w.sum()
    if s <= 0:
        return 0.0
    w = w / s
    return 1.0 / np.sum(w**2)

def systematic_resampling(weights, rng):
    """Systematic resampling. Returns indices (Ne,)."""
    N = len(weights)
    positions = (rng.random() + np.arange(N)) / N
    cum_sum = np.cumsum(weights)
    idx = np.zeros(N, dtype=int)
    i = j = 0
    while i < N:
        if positions[i] < cum_sum[j]:
            idx[i] = j
            i += 1
        else:
            j += 1
    return idx

def jitter_particles(particles, jitter_params):
    """
    Jitter each dim at step i using your schedule dict.
    NOTE: use keys sd/low/upp from your dict (not 'high').
    """
    #step_key = "100 steps" #if i < 160 else "200 steps"
    for j, pcol in enumerate(particles.T):
        params = jitter_params[j]
        sd  = params["sd"]
        low = params["low"]
        upp = params["upp"]
        # vectorized: each particle's mean is its current value
        means = particles[:, j]
        #sd = np.maximum(means.copy()*0.25, 2e-3)
        particles[:, j] = get_truncated_normal(means, sd, low, upp).rvs()
    return particles
    

def jitter_some_particles(particles, jitter_params, frac=0.3, rng=None):
    """ Jitter a fraction of particles, leave others untouched. """
    Ne, d = particles.shape
    rng = np.random.default_rng() if rng is None else rng

    n_jitter = int(frac * Ne)
    idx_jitter = rng.choice(Ne, n_jitter, replace=False)

    new_particles = particles.copy()
    new_particles[idx_jitter] = jitter_particles(
        particles[idx_jitter], jitter_params)
    return new_particles

def get_truncated_normal(mean, sd, low, upp):
    """truncnorm object centered at each 'mean' element."""
    return truncnorm((low - mean)/sd, (upp - mean)/sd, loc=mean, scale=sd)


