#!/usr/bin/env python
# coding: utf-8

from __future__ import annotations


from typing import Optional, Sequence, Tuple
import numpy as np
import matplotlib.pyplot as plt

from io_utils import load_curve

from utils import downsample_to_steps
    
# 1) Contrast + layer coverage
def plot_contrast_and_coverage(results, contrast_true=None, coverage_true=None, save=None):
    """
    Plots mean estimated contrast vs. (optional) true + noisy contrast,
    and per-layer mean coverage.
    """
    t   = results["t"]
    Crm = results["contrast_mean"].ravel()      # PF mean contrast
    C   = results["coverage_mean"]              # (steps, n_layers)

    fig, ax = plt.subplots(1, 2, dpi=150)

    #--------- Contrast-------------------------------
    if contrast_true is not None:
        ct = contrast_true
        if ct.shape[0] != t.shape[0]:
            ct = downsample_to_steps(ct, t.shape[0])
        ax[0].plot(t, ct, label=r"$C_r(t)$ (true)", c="navy", linewidth=1)
        ax[0].set_ylim(-1.05, 0.2)

    # 90% band if present
    if "contrast_q05" in results and "contrast_q95" in results:
            lo = results["contrast_q05"].ravel()
            hi = results["contrast_q95"].ravel()
            ax[0].fill_between(t, lo, hi, alpha=0.2, label="90% band")

    ax[0].plot(t, Crm, label=r"$\hat C_r(t)$ (Est)", color='g', alpha=0.8)
    #ax[0].plot(t, Crm, linewidth=0.7, alpha=0.7)
    # ax[0].plot(t, Crm, label=r"$\hat C_r(t)$ (Est)")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Contrast")
    ax[0].grid(alpha=0.3); ax[0].legend()#; ax[0].set_title("Contrast")

    # # Layer coverage (all layers)
    # if C.ndim == 2:
    #     ax[1].plot(t, C, linestyle="--")
    # else:
    #     # If you pass a single layer mean (steps,), still plot it
    #     ax[1].plot(t, C.ravel())
    # if coverage_true is not None:
    #     layer = coverage_true
    #     if layer.shape[0] != t.shape[0]:
    #         layer = downsample_to_steps(layer, t.shape[0])
    #     ax[1].plot(t, layer, linestyle="--", alpha=0.6)
    # ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Coverage")
    # ax[1].grid(alpha=0.3)#; ax[1].set_title("Layer Coverage")
    # ----------------------------------------------------------------
    if coverage_true is not None:
        layer = coverage_true
        if layer.shape[0] != t.shape[0]:
            layer = downsample_to_steps(layer, t.shape[0])

        if layer.ndim == 1:
            ax[1].plot(t, layer, color="navy", lw=2)

        else:
            n_layers = layer.shape[1]

            # dark → lighter green tones
            colors = plt.cm.Blues(np.linspace(0.85, 0.35, n_layers))

            for j in range(n_layers):
                y_true = layer[:, j]

                # ----- TRUE (solid) -----
                ax[1].plot(
                    t,
                    y_true,
                    lw=1.6,
                    alpha=0.95,
                    color=colors[j]
                )

                # label inside curve
                idx = np.argmax(np.gradient(y_true))

                ax[1].text(
                    t[idx],
                    y_true[idx],
                    f"{j + 1}",
                    ha="center",
                    va="center",
                    fontsize=6,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.25)
                )

                # ----- ESTIMATED (dashed) -----
                if C.ndim == 2:
                    ax[1].plot(
                        t,
                        C[:, j],
                        linestyle="--",
                        lw=1.2,
                        alpha=0.9,
                        color="green"#colors[j]
                    )

    else:
        # fallback if no true data
        if C.ndim == 2:
            ax[1].plot(t, C, linestyle="--")
        else:
            ax[1].plot(t, C.ravel(), linestyle="--")

    ax[1].set_xlabel("Time (s)")
    ax[1].set_ylabel("Coverage")
    ax[1].grid(alpha=0.3)
    #---------------------------------------------------------------------

    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, ax

# 2) Time-varying parameter trajectories (Θ(t)): estimate vs. true (+ optional bands)
def plot_param_trajectories(results, theta_true_traj=None, param_names=None, save=None):
    t = results["t"]

    # Cloud: (steps, Ne, d)
    K_cloud = np.asarray(results["K_state"])
    steps, Ne, d = K_cloud.shape

    if param_names is None:
        param_names = [rf"$\Theta_{i+1}(t)$" for i in range(d)]

    # Align lengths with time
    n = min(len(t), steps)
    t_plot = t[:n]
    K_cloud = K_cloud[:n]  # (n, Ne, d)

    # Mean + 90% band
    K_mean = K_cloud.mean(axis=1)                 # (n, d)
    q05 = np.percentile(K_cloud, 5, axis=1)       # (n, d)
    q95 = np.percentile(K_cloud, 95, axis=1)      # (n, d)

    # True trajectory (optional) -> align to n
    theta_true = None
    if theta_true_traj is not None:
        theta_true_traj = np.asarray(theta_true_traj)
        if theta_true_traj.shape[0] != n:
            stride = max(1, theta_true_traj.shape[0] // n)
            theta_true = theta_true_traj[np.r_[np.arange(0, theta_true_traj.shape[0], stride), -1]][:n]
        else:
            theta_true = theta_true_traj[:n]

    # Grid
    rows = 2 if d <= 4 else int(np.ceil(d / 3))
    cols = 2 if d <= 4 else 3
    fig, axs = plt.subplots(rows, cols, figsize=(5 * cols, 3.5 * rows), dpi=150, squeeze=False)
    axs = axs.flatten()

    for i in range(d):
        ax = axs[i]

        # 90% band
        ax.fill_between(
            t_plot, q05[:, i], q95[:, i],
            alpha=0.2, linewidth=0,
            label="90% ensemble band" if i == 0 else None
        )

        # Mean estimate
        ax.scatter(t_plot, K_mean[:, i], linewidth=1.2, s=2, label=rf"$\hat\Theta_{i+1}(t)$ mean" if i == 0 else None, color='g')
        ax.plot(t_plot, K_mean[:, i], linewidth=0.7, alpha=0.7)

        # Optional: a few particles (helps intuition without clutter)
        # for k in range(min(10, Ne)):
        #     ax.plot(t_plot, K_cloud[:, k, i], alpha=0.08)

        # True
        if theta_true is not None:
            ax.plot(t_plot, theta_true[:, i], label=rf"$\Theta_{i+1}(t)$ true" , color="blue")

        ax.set_xlabel("Time (s)")
        ax.set_ylabel(f"{param_names[i]} Param value")
        ax.grid(alpha=0.3)
        #ax.set_title(param_names[i])
        ax.legend()

    for j in range(d, len(axs)):
        axs[j].axis("off")

    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, axs

def plot_initial_params(results, theta0_true=None, param_names=None,save=None):
    """
    Plots per-time estimates of the 'initial' parameter vector (K0_state)
    vs. the true constant initial parameter values.
    """
    t = results["t"]
    K0 = results["K0_state"]  # (steps, d)
    steps, d = K0.shape

    if param_names is None:
        param_names = [rf"$(\theta_0)_{i+1}$" for i in range(d)]

    # Align lengths
    n = min(len(t), K0.shape[0])
    t0  = t[:n]
    K0  = K0[:n]
    
    # Credible bands from particles0_hist (optional)
    Ph = results.get("particles0_hist", None)     # (steps, Ne, d)
    q05 = q95 = t_band = None
    if Ph is not None and Ph.ndim == 3:
        m = min(Ph.shape[0], n)
        q05 = np.percentile(Ph[:m], 5,  axis=1)
        q95 = np.percentile(Ph[:m], 95, axis=1)
        t_band = t[:m]
        
    # grid
    rows = 2 if d <= 4 else int(np.ceil(d / 3))
    cols = 2 if d <= 4 else 3
    fig, axs = plt.subplots(rows, cols, figsize=(5*cols, 3.5*rows), dpi=150, squeeze=False)
    axs = axs.flatten()

    for i in range(d):
        ax = axs[i]
        if q05 is not None and q95 is not None:
            ax.fill_between(t_band, q05[:, i], q95[:, i], alpha=0.2, linewidth=0, label="90% ensemble band" if i == 0 else None)
            
        ax.scatter(t, K0[:, i], s=2, label=rf"$\hat\Theta_{i+1}(0)$ est",  color='g')
        ax.plot(t, K0[:, i], linewidth=0.7, alpha=0.7)

        if theta0_true is not None:
            theta0 = np.asarray(theta0_true)
            ax.plot(t, np.full_like(t, theta0[i], dtype=float),
                    label=rf"$\Theta_{i+1}(0) = {theta0[i]:.5f}$", color='b')

        ax.set_xlabel("Time (s)"); ax.set_ylabel(f"{param_names[i]} Param value"); ax.grid(alpha=0.3)
        #ax.set_title(param_names[i]);
        if i == 0:
            ax.legend()
        #ax.set_ylim([0.0, 0.1])

    for j in range(d, len(axs)):
        axs[j].axis("off")

    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=150)
    return fig, axs

def plot_curve_vs_obs_and_coverage(results, contrast_true=None, coverage_true=None, save=None):
    """
    Plots estimated contrast curve vs noisy observations (scatter),
    and the true coverage vs estimated coverage.
    """
    t   = results["t"]
    Crm = results["contrast_mean"].ravel()      # estimated contrast (curve)
    Crn = results.get("contrast_noisy", None)   # noisy observations
    Cest = results["coverage_mean"]             # estimated coverage (steps, n_layers)

    fig, ax = plt.subplots(1, 2, dpi=200)

    # Contrast: curve vs observations
    #ax[0].plot(t, Crm, label=r"$\hat C_r(t)$ (est.)")
    if Crn is not None:
        cn = Crn
        if cn.shape[0] != t.shape[0]:
            cn = downsample_to_steps(cn, t.shape[0])
        ax[0].scatter(t, cn,  s=3, alpha=0.5, color="green")
        ax[0].plot(t, cn, alpha=0.3, label=r"$C_r(t)$ (obs)", color="blue")
    if contrast_true is not None:
        ct = contrast_true
        if ct.shape[0] != t.shape[0]:
            ct = downsample_to_steps(ct, t.shape[0])
        ax[0].plot(t, ct, '--', label=r"$C_r(t)$ (true)")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Contrast")
    ax[0].grid(alpha=0.3); ax[0].legend()#; ax[0].set_title("Contrast: curve vs obs")

    if coverage_true is not None:
        Ctrue = coverage_true
        if Ctrue.shape[0] != t.shape[0]:
            Ctrue = downsample_to_steps(Ctrue, t.shape[0])
        if Ctrue.ndim == 2:
            ax[1].plot(t, Ctrue, '--')#, label="True coverage")
        else:
            ax[1].plot(t, Ctrue.ravel(), '--')#, label="True coverage")

    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Coverage")
    ax[1].grid(alpha=0.3)#;  ax[1].set_title("Layer Coverage")

    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, ax

    import numpy as np
import matplotlib.pyplot as plt

def plot_true_from_h5(
    h5_path,
    steps=None,                 # e.g., 450 to match your PF grid; None = full resolution
    add_obs_noise_sigma=None,   # e.g., 0.025 to visualize noisy obs; None = no noise
    layer_subset=None,          # e.g., [0,1,2] to plot specific layers; None = all layers
    plot_coverage_mean=False,   # also plot mean coverage across layers
    save=None
):
    """
    Visualize truth directly from the saved HDF5:
      - True contrast curve C_r(t)
      - Optional noisy observations (scatter) generated on the fly
      - Layer coverages (all or a subset), and/or mean coverage

    Assumes `load_curve(h5_path)` is available and returns keys:
      t, contrast, coverage, (T,P,R,theta0,theta_seq)

    Parameters
    ----------
    steps : int or None
        If provided, downsample all series to this number of steps.
    add_obs_noise_sigma : float or None
        If provided, add N(0, sigma) noise to contrast to visualize "observations".
    layer_subset : list[int] or None
        Indices of layers to plot. Defaults to all.
    plot_coverage_mean : bool
        If True, also plot the mean coverage across layers.
    save : str or None
        Path to save figure (PNG/PDF). If None, just returns fig, ax.

    Returns
    -------
    fig, ax : matplotlib Figure and Axes
    """
    D = load_curve(h5_path)
    t = np.asarray(D["t"]).ravel()
    ct = np.asarray(D["contrast"]).ravel()
    C  = np.asarray(D["coverage"])  # shape (T_steps, n_layers)

    # Downsample helper (uses your existing function if present)
    def _down(x, n):
        if n is None or n == len(x):
            return x
        # use your project helper if available
        if "downsample_to_steps" in globals():
            return downsample_to_steps(x, int(n))
        # simple linear interpolation fallback
        x = np.asarray(x)
        idx = np.linspace(0, len(x)-1, int(n))
        if x.ndim == 1:
            return np.interp(idx, np.arange(len(x)), x)
        else:
            # per column
            out = np.zeros((int(n), x.shape[1]))
            for j in range(x.shape[1]):
                out[:, j] = np.interp(idx, np.arange(len(x)), x[:, j])
            return out

    # Determine target steps if requested
    if steps is not None:
        t_ds  = _down(t, steps)
        ct_ds = _down(ct, steps)
        C_ds  = _down(C, steps)
    else:
        t_ds, ct_ds, C_ds = t, ct, C

    # Optional noisy obs for visualization
    if add_obs_noise_sigma is not None:
        rng = np.random.default_rng(0)
        cn = ct_ds + rng.normal(0.0, add_obs_noise_sigma, size=ct_ds.shape)
    else:
        cn = None

    # Layer selection
    if layer_subset is not None:
        C_plot = C_ds[:, layer_subset]
        layer_labels = [f"Layer {j}" for j in layer_subset]
    else:
        C_plot = C_ds
        layer_labels = [f"Layer {j}" for j in range(C_ds.shape[1])]

    # --- Plot ---
    fig, ax = plt.subplots(1, 2, dpi=200)

    # (1) Contrast: true and (optional) noisy obs
    ax[0].plot(t_ds, ct_ds, label=r"$C_r(t)$ (true)", c="navy")
    ax[0].set_ylim(-1.05,0.2)
    if cn is not None:
        ax[0].scatter(t_ds, cn, s=1, c = "orange", alpha=0.45, label="obs (noisy)")
        ax[0].plot(t_ds, cn, alpha=0.5, c = "orange")
    ax[0].set_xlabel("Time (s)"); ax[0].set_ylabel("Contrast")
    ax[0].grid(alpha=0.3); ax[0].legend()#; #ax[0].set_title("Contrast (truth vs obs)")

    # (2) Coverage: layers (and optional mean)
    # if C_plot.ndim == 1:
    #     ax[1].plot(t_ds, C_plot, label="coverage")
    # else:
    #     for j in range(C_plot.shape[1]):
    #         ax[1].plot(t_ds, C_plot[:, j], lw=1.0, alpha=0.9, linestyle="--", label=layer_labels[j] if len(layer_labels)==C_plot.shape[1] else None)
    if C_plot.ndim == 1:
        ax[1].plot(t_ds, C_plot, color="navy", label="coverage")

    else:
        n_layers = C_plot.shape[1]

        # generate tones of green (dark -> lighter)
        colors = plt.cm.Blues(np.linspace(0.85, 0.35, n_layers))

        for j in range(n_layers):
            y = C_plot[:, j]

            ax[1].plot(
                t_ds,
                y,
                lw=1.5,
                alpha=0.95,
                # linestyle="--",
                color=colors[j],
                label=layer_labels[j] if len(layer_labels) == n_layers else None
            )

            # ---- position label on curve ----
            idx = np.argmax(np.gradient(y))  # steepest point

            ax[1].text(
                t_ds[idx],
                y[idx],
                f"{j + 1}",
                ha="center",
                va="center",
                fontsize=6,
                color="black",
                bbox=dict(facecolor="white", edgecolor="none", pad=0.25)
            )
    if plot_coverage_mean and C_plot.ndim == 2:
        ax[1].plot(t_ds, C_plot.mean(axis=1), lw=2.0, label="mean coverage")

    ax[1].set_xlabel("Time (s)"); ax[1].set_ylabel("Coverage")
    ax[1].grid(alpha=0.3)#; #ax[1].set_title("Layer Coverage")
    if (layer_subset is not None) or plot_coverage_mean:
        ax[1].legend(ncol=2, fontsize=8)
    #ax[1].set_axis_off()
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, ax

def plot_theta_from_h5(
    h5_path,
    steps=None,        # e.g. 450 to match PF grid; None = full resolution
    param_names=None,  # list of 4 names, e.g. [r"$k_n$", r"$k_g$", ...]
    save=None
):
    """
    Plot time-varying kinetic parameters theta_seq from the saved HDF5.

    Assumes `load_curve(h5_path)` returns keys including:
      - t          : time array
      - theta_seq  : array of shape (T_steps, 4) or (4, T_steps)
    """
    D = load_curve(h5_path)
    t = np.asarray(D["t"]).ravel()
    theta = np.asarray(D["theta_seq"])

    # Make sure theta has shape (T_steps, 4)
    if theta.ndim != 2:
        raise ValueError(f"theta_seq must be 2D, got shape {theta.shape}")
    if theta.shape[0] == 4 and theta.shape[1] == len(t):
        theta = theta.T  # (T,4)
    elif theta.shape[1] == 4 and theta.shape[0] == len(t):
        pass  # already (T,4)
    else:
        raise ValueError(
            f"Unexpected theta_seq shape {theta.shape} for time length {len(t)}"
        )

    # Downsample helper (same spirit as before)
    def _down(x, n):
        if n is None or n == len(x):
            return x
        if "downsample_to_steps" in globals():
            return downsample_to_steps(x, int(n))
        x = np.asarray(x)
        idx = np.linspace(0, len(x) - 1, int(n))
        if x.ndim == 1:
            return np.interp(idx, np.arange(len(x)), x)
        else:
            out = np.zeros((int(n), x.shape[1]))
            for j in range(x.shape[1]):
                out[:, j] = np.interp(idx, np.arange(len(x)), x[:, j])
            return out

    # Downsample
    if steps is not None:
        t_ds = _down(t, steps)
        theta_ds = _down(theta, steps)
    else:
        t_ds, theta_ds = t, theta

    # Default parameter names
    if param_names is None:
        param_names = [r"$\theta_1$", r"$\theta_2$", r"$\theta_3$", r"$\theta_4$"]

    # --- Plot ---
    fig, axs = plt.subplots(2, 2, figsize=(8, 5), dpi=200, sharex=True)
    axs = axs.ravel()

    for j in range(4):
        axs[j].plot(t_ds, theta_ds[:, j])
        axs[j].set_ylabel(param_names[j])
        axs[j].grid(alpha=0.3)

    for ax in axs[2:]:
        ax.set_xlabel("Time (s)")

    fig.suptitle("Time-varying kinetic parameters", y=1.02)
    fig.tight_layout()

    if save is not None:
        fig.savefig(save, bbox_inches="tight", dpi=300)

    return fig, axs

def plot_controls_from_h5(h5_path, steps=None, save=None):
    """
    Plot control variables T, P, R vs time from an HDF5 file.
    Assumes load_curve returns keys 't', 'T', 'P', 'R'.
    """
    D = load_curve(h5_path)
    t = np.asarray(D["t"]).ravel()
    T = np.asarray(D["T"]).ravel()
    P = np.asarray(D["P"]).ravel()
    R = np.asarray(D["R"]).ravel()

    def _down(x, n):
        if n is None or n == len(x):
            return x
        if "downsample_to_steps" in globals():
            return downsample_to_steps(x, int(n))
        x = np.asarray(x)
        idx = np.linspace(0, len(x)-1, int(n))
        return np.interp(idx, np.arange(len(x)), x)

    if steps is not None:
        t_ds = _down(t, steps)
        T_ds = _down(T, steps)
        P_ds = _down(P, steps)
        R_ds = _down(R, steps)
    else:
        t_ds, T_ds, P_ds, R_ds = t, T, P, R

    fig, ax = plt.subplots(3, 1, sharex=True, dpi=200, figsize=(6, 6))

    ax[0].plot(t_ds, T_ds)
    ax[0].set_ylabel("T (K)")
    ax[0].grid(alpha=0.3)

    ax[1].plot(t_ds, P_ds)
    ax[1].set_ylabel("P (Torr)")
    ax[1].grid(alpha=0.3)

    ax[2].plot(t_ds, R_ds)
    ax[2].set_ylabel("R (Hz)")
    ax[2].set_xlabel("Time (s)")
    ax[2].grid(alpha=0.3)

    #fig.suptitle("Control Variables vs Time")
    fig.tight_layout()
    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)
    return fig, ax

def plot_pointwise_nrmse(t, y_true, y_est, norm="range", label=None,
                         scale="linear", eps=1e-12, save=None):
    """
    Plot pointwise normalized error (|y_est - y_true|).

    Parameters
    ----------
    t : array (T,)
        Time grid
    y_true : array (T,)
        Ground-truth signal
    y_est : array (T,)
        Estimated signal
    norm : {"range","std","none"}
        How to normalize errors:
        - "range": divide by max(y_true)-min(y_true)
        - "std": divide by std(y_true)
        - "none": raw error
    scale : {"linear","log"}
        y-axis scale
    eps : float
        Small offset to avoid log(0) when scale="log"
    save : str or None
        If given, path to save the figure (e.g. "error_plot.png")
    """
    y_true, y_est = np.asarray(y_true), np.asarray(y_est)
    if y_true.shape != y_est.shape:
        raise ValueError("Shape mismatch between true and estimated")

    err = np.abs(y_est - y_true)
    if norm == "range":
        denom = np.max(y_true) - np.min(y_true)
        print(denom)
        err /= denom if denom != 0 else 1.0
    elif norm == "std":
        denom = np.std(y_true)
        err /= denom if denom != 0 else 1.0
    elif norm == "none":
        pass
    else:
        raise ValueError("norm must be 'range','std','none'")

    if scale == "log":
        err = err + eps

    fig, ax = plt.subplots(dpi=200)
    ax.plot(t, err, lw=1.5, label=label or "pointwise error")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Error" if norm=="none" else f"NRMSE ({norm})")
    ax.set_yscale(scale)
    ax.grid(alpha=0.3, which="both" if scale=="log" else "major")
    ax.legend()
    ax.set_ylim([-0.001, 0.1])
    fig.tight_layout()

    if save:
        fig.savefig(save, bbox_inches="tight", dpi=300)

    return fig, ax
    

