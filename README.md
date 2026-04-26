# Thin Film Growth — Joint State-Parameter Estimation

This folder contains the forward model, AugEnKF filter implementation,
and filtering experiments for Chapter 4 of the dissertation:

> López Fajardo, R.Y. *Model–Data Integration in Complex Dynamical Systems:
> Applications in Materials Synthesis.* Florida State University, 2026.

---

## Problem

Real-time joint estimation of latent layer coverages $f(t)$ and intrinsic
kinetic parameters $\theta_0 = [k_{n1}, k_{gr1}, k_{n2}, k_{gr2}]$ from
in situ optical reflectivity contrast measurements during pulsed laser
deposition (PLD).

**Forward model:** multilayer autocatalytic kinetic model
$$\dot{f}_i = (k_{ni} + k_{gri} f_i)(f_{i-1} - f_i), \quad i = 1, \ldots, d$$

**Observation model:** $Y_t = m \cdot f_t + \varepsilon_t$,
$\varepsilon_t \sim \mathcal{N}(0, \sigma_{obs}^2)$

**Filter:** Augmented Ensemble Kalman Filter (AugEnKF) for joint
state-parameter estimation, following the augmented state-space formulation
of Yang & DelSole (2009) with ensemble jittering over a compact parameter
domain following Crisan & Míguez (2018).

---

## Files

| File | Description |
|------|-------------|
| `models.py` | `MultiLayerCoverageModel` class and `propagate_one_step` |
| `filter.py` | `enkf_update_aug` and `run_aug_enkf` |
| `utils.py` | Particle initialization, jittering, resampling utilities |
| `io_utils.py` | HDF5 loading/saving, directory management |
| `plotting.py` | Visualization functions for contrast, coverage, parameters |
| `00_generate_data.ipynb` | Generates synthetic datasets (Groups 1–3) |
| `01_run_filter.ipynb` | Runs AugEnKF on a selected curve |
| `02_visualize.ipynb` | Loads results and produces thesis figures |

---

## Usage

Run notebooks in order:

```
00_generate_data.ipynb   →   01_run_filter.ipynb   →   02_visualize.ipynb
```

To filter a specific curve, set `GROUP` and `RUN` at the top of
`01_run_filter.ipynb` and `02_visualize.ipynb`:

```python
GROUP = 3   # 1, 2, or 3
RUN   = 22  # 0 to 49
```

---

## Scope

This repository shares the synthetic data generation pipeline and the
AugEnKF filtering experiments for the single-curve validation scenario
reported in the thesis. Control-oriented notebooks (closed-loop inference,
DPC) are not included as that work is ongoing.

The notebooks illustrate the single-curve calibration experiment reported
in the thesis. The user selects the group (1, 2, or 3), the run index
(0--49), and the number of curves to generate in `00_generate_data.ipynb`.
Since the synthetic curves are generated with fixed seeds they will be
reproducible across runs of the notebook, but will differ from the original
thesis experiments which were run without a fixed seed. The generated
trajectories follow the same statistical characteristics and parameter
distributions, and the filter is expected to produce qualitatively
equivalent results. Quantitative differences are expected due to both the
different synthetic curves and the sensitivity of the AugEnKF to
hyperparameter choices (jitter schedule, ensemble size, observation noise
level) -- small changes in these values can affect convergence speed and
parameter estimates, particularly in the early assimilation window.

The forward model and synthetic data pipeline are designed to be modular
and can be extended to incorporate additional sources of uncertainty or
time-varying parameter regimes. Such extensions may require revisiting the
choice of inference method, as discussed in the limitations section.

The multi-curve and noise sweep experiments follow the same filtering
pipeline applied in batch; the code can be straightforwardly extended to
those settings by iterating `01_run_filter.ipynb` over the desired group
and run indices.

---

## Dependencies

```bash
pip install numpy scipy matplotlib h5py tqdm
```

---

## Attribution

The in situ laser reflectivity diagnostic, optical contrast model, and
kinetic modeling framework for 2D thin film growth are introduced in:

> Puretzky, A.A., Lin, Y.-C., Liu, C., Strasser, A.M., Yu, Y., Canulescu, S.,
> Rouleau, C.M., Xiao, K., Duscher, G., & Geohegan, D.B. (2020).
> *In situ laser reflectivity to monitor and control the nucleation and
> growth of atomically thin 2D materials.*
> 2D Materials, 7(2), 025048.
> https://doi.org/10.1088/2053-1583/ab7a72

The online Bayesian state estimation framework for single-layer growth
monitoring, and the first demonstration of real-time parameter estimation
in a deployed PLD system, is presented in:

> Harris, S.B., López Fajardo, R.Y., Puretzky, A.A., Xiao, K., Bao, F.,
> & Vasudevan, R.K. (2025).
> *Online Bayesian state estimation for real-time monitoring of growth
> kinetics in thin film synthesis.*
> Nano Letters, 25(6), 2444--2451.
> https://doi.org/10.1021/acs.nanolett.4c05921

The multilayer kinetic model and the empirical mapping between control
variables $(T, P, R)$ and kinetic parameters (Arrhenius temperature
dependence, Beer--Lambert pressure attenuation) were developed in ongoing
collaboration with Sumner B. Harris (Oak Ridge National Laboratory) and
are not yet reported in a separate publication. The forward model
implementation in `models.py` reflects this extended framework.

The contributions of this repository are: the synthetic dataset design
across three groups with time-varying control inputs, and the development
and validation of the AugEnKF filtering pipeline for joint state--parameter
estimation across the four experimental scenarios reported in Chapter 4
of the dissertation.

The augmented state-space formulation and decoupled Kalman gain structure follow:

> Yang, X., & DelSole, T. (2009). *Using the ensemble Kalman filter to
> estimate multiplicative model parameters.* Tellus A, 61(5), 601--609.
> https://doi.org/10.1111/j.1600-0870.2009.00407.x

The implementation uses perturbed observations (classic EnKF) rather than
the ensemble square root filter of that paper, and replaces their temporal
smoothing with an ensemble jittering strategy over a compact parameter domain,
following the recursive nested particle filtering framework of:

> Crisan, D., & Míguez, J. (2018). *Nested particle filters for online
> parameter estimation in discrete-time state-space Markov models.*
> Bernoulli, 24(4A), 3039--3086.
> https://doi.org/10.3150/17-BEJ954

The use of a compact parameter domain (truncated Gaussian prior, bounded
jittering kernel in `utils.py`) is informed by the theoretical requirements
of Crisan & Míguez (2018) for their nested particle filter. While those
convergence guarantees apply specifically to the nested PF framework and do
not transfer directly to the AugEnKF, the same principles -- restricting
parameters to physically admissible ranges and using small-variance jittering
kernels -- are adopted here as practically motivated design choices.

---

## Limitations

This implementation involves several modeling assumptions and design
constraints, including the empirical control variable mapping, parameter
identifiability windows, and the suitability of the AugEnKF under the
current problem structure. A detailed discussion of these limitations and
the algorithmic selection process that led to the AugEnKF is provided in
Chapter 4 of the dissertation:

> López Fajardo, R.Y. *Model--Data Integration in Complex Dynamical
> Systems: Applications in Materials Synthesis.*
> Florida State University, 2026.
