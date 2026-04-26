"""
Filters for multilayer kinetics synthetic experiments.

Implements the Augmented Ensemble Kalman Filter (AugEnKF) for joint
state-parameter estimation of layer coverages f(t) and intrinsic kinetic
parameters theta0.

The augmented state-space formulation and decoupled Kalman gain structure
follow:

    Yang, X., & DelSole, T. (2009). Using the ensemble Kalman filter to
    estimate multiplicative model parameters. Tellus A, 61(5), 601-609.
    https://doi.org/10.1111/j.1600-0870.2009.00407.x

The implementation uses perturbed observations (classic EnKF) rather than
the ensemble square root filter of that paper, and replaces their temporal
smoothing for multiplicative parameters with an ensemble jittering strategy.

The use of a compact parameter domain (bounded support enforced via
truncated Gaussian priors and clipping) and the jittering of parameter
particles via a Markov kernel are motivated by the recursive nested
particle filtering framework of:

    Crisan, D., & Miguez, J. (2018). Nested particle filters for online
    parameter estimation in discrete-time state-space Markov models.
    Bernoulli, 24(4A), 3039-3086.
    https://doi.org/10.3150/17-BEJ954

In that framework, convergence requires the parameter space to be compact
and the jittering kernel variance to be sufficiently small. Yang & DelSole
(2009) does not impose or discuss these requirements.
"""
from __future__ import annotations

import numpy as np
from tqdm import tqdm

def enkf_update_aug(
    ensemble_f: np.ndarray,
    ensemble_theta: np.ndarray,
    y: float,
    M: np.ndarray,
    obs_sigma: float,
    rng: np.random.Generator,
    inflation: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Augmented EnKF update for scalar observation y = M·f + eps.

    Parameters
    ----------
    ensemble_f : (Ne, nx)
        State ensemble (layer coverages).
    ensemble_theta : (Ne, np)
        Parameter ensemble (static parameters carried along).
    y : float
        Observation at current time.
    M : (nx,)
        Observation weights so that H(f)=M·f.
    obs_sigma : float
        Observation noise std.
    rng : np.random.Generator
        RNG used for perturbed-observation EnKF.
    inflation : float
        Multiplicative inflation applied to anomalies (e.g. 0.01–0.05).

    Returns
    -------
    ensemble_f_upd, ensemble_theta_upd
    """
    Ne, nx = ensemble_f.shape
    np_ = ensemble_theta.shape[1]

    xf_mean = ensemble_f.mean(axis=0)         # (nx,)
    xt_mean = ensemble_theta.mean(axis=0)     # (np,)
    Af = ensemble_f - xf_mean                 # (Ne, nx)
    At = ensemble_theta - xt_mean             # (Ne, np)

    if inflation > 0.0:
        Af *= (1.0 + inflation)
        At *= (1.0 + inflation)

    # forecasted observation per member
    y_fore = (ensemble_f @ M).reshape(Ne, 1)  # (Ne,1)

    # perturbed obs
    y_pert = y + obs_sigma * rng.standard_normal((Ne, 1))

    # HA = Af @ M since theta not directly observed
    HA = (Af @ M).reshape(Ne, 1)

    # Cross-covariances
    Pxf_y = (Af.T @ HA) / (Ne - 1)            # (nx,1)
    Pxt_y = (At.T @ HA) / (Ne - 1)            # (np,1)

    # Obs variance
    R = obs_sigma**2
    Pyy = ((HA.T @ HA) / (Ne - 1) + R).item() # scalar

    # Kalman gains
    Kf = Pxf_y / Pyy                          # (nx,1)
    Kt = Pxt_y / Pyy                          # (np,1)

    innov = y_pert - y_fore                   # (Ne,1)

    ensemble_f_upd = ensemble_f + (innov @ Kf.T)
    ensemble_theta_upd = ensemble_theta + (innov @ Kt.T)

    # Coverage bounds (physical)
    ensemble_f_upd = np.clip(ensemble_f_upd, 0.0, 1.0)
    return ensemble_f_upd, ensemble_theta_upd


def run_aug_enkf(
    *,
    t: np.ndarray,
    contrast_noisy: np.ndarray,
    T: np.ndarray,
    P: np.ndarray,
    R: np.ndarray,
    M: np.ndarray,
    theta0_true: np.ndarray | None,
    coverage_true: np.ndarray | None,
    contrast_true: np.ndarray | None,
    model,
    propagate_one_step,
    init_state_ensemble: np.ndarray,
    init_param_ensemble: np.ndarray,
    jitter_some_particles_fn=None,
    jitter_params=None,
    jitter_frac: float = 0.2,
    obs_sigma: float = 0.04,
    inflation: float = 0.02,
    rng: np.random.Generator | None = None,
):
    """
    Run AugEnKF over a single time series.

    You pass your existing model + propagate_one_step, and your init ensembles.
    This keeps the filter code isolated from data loading / plotting.

    Returns a dict with histories suitable for your plotting utilities.
    """
    rng = np.random.default_rng() if rng is None else rng

    steps = len(t)
    Ne, state_dim = init_state_ensemble.shape
    param_dim = init_param_ensemble.shape[1]

    layers_particles = init_state_ensemble.copy()
    theta_particles = init_param_ensemble.copy()

    Layers_est = np.zeros((steps, state_dim))
    Theta0_est = np.zeros((steps, param_dim))
    K_state = np.zeros((steps, Ne, param_dim))         # time-varying effective kinetics cloud

    layers_cloud_hist = np.zeros((steps, Ne, state_dim))
    theta_cloud_hist = np.zeros((steps, Ne, param_dim))

    Layers_est[0] = layers_particles.mean(axis=0)
    Theta0_est[0] = theta_particles.mean(axis=0)
    layers_cloud_hist[0] = layers_particles
    theta_cloud_hist[0] = theta_particles

    rates_cloud = np.zeros((Ne, param_dim))
    # time loop
    for i in tqdm(range(1, steps), desc="AugEnKF", unit="step"):
        Ti = T[i-1:i]
        Pi = P[i-1:i]
        Ri = R[i-1:i]

        # optional jitter to avoid ensemble collapse
        if jitter_some_particles_fn is not None and jitter_params is not None and jitter_frac > 0:
            theta_particles = jitter_some_particles_fn(
                theta_particles, jitter_params, jitter_frac, rng=rng
            )
            # clip to physically admissible range after jitter
            lower = np.array([0.0, 0.0, 0.0, 0.0])
            upper = np.array([2.0, 0.3, 2.0, 0.4])
            theta_particles = np.clip(theta_particles, lower, upper)

        # forecast: propagate each ensemble member with its own theta
        for j in range(Ne):
            # adapt this attribute name to your model class if needed
            if hasattr(model, "initial_rates"):
                model.initial_rates = theta_particles[j]
            elif hasattr(model, "theta0"):
                model.theta0 = theta_particles[j]
            else:
                raise AttributeError("Model has no attribute 'initial_rates' or 'theta0' to set per-particle parameters.")

            layers_particles[j], _, rates_cloud[j] = propagate_one_step(
                model, t, i, controls_slice=(Ti, Pi, Ri), prev_cov_slice=layers_particles[j]
            )

        # analysis
        y_obs = float(contrast_noisy[i])
        layers_particles, theta_particles = enkf_update_aug(
            layers_particles, theta_particles, y_obs, M, obs_sigma, rng=rng, inflation=inflation
        )

        # diagnostics / summaries
        K_state[i] = rates_cloud

        Layers_est[i] = layers_particles.mean(axis=0)
        Theta0_est[i] = theta_particles.mean(axis=0)
        layers_cloud_hist[i] = layers_particles
        theta_cloud_hist[i] = theta_particles

    # implied contrast history
    Cr_hist = (layers_cloud_hist @ M).reshape(steps, Ne, 1)
    Cr_mean = Cr_hist.mean(axis=1).squeeze(-1)

    return dict(
        t=t, T=T, P=P, R=R,
        contrast=contrast_true,
        contrast_noisy=contrast_noisy,
        coverage_true=coverage_true,
        theta0_true=theta0_true,
        K_state=K_state,
        K0_state=Theta0_est,
        coverage_mean=Layers_est,
        contrast_mean=Cr_mean,
        layers_cloud_hist=layers_cloud_hist,
        theta_cloud_hist=theta_cloud_hist,
    )
