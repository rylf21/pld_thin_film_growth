from pathlib import Path
import os
import h5py
import numpy as np

# Project root = two levels up from this file
_PROJECT_ROOT = Path(__file__).resolve().parents[0]
# User can override with env var
DATA_DIR = _PROJECT_ROOT / "data"
SYNTHETIC_DIR = DATA_DIR / "synthetic_curves"
ESTIMATION_DIR = DATA_DIR / "estimation"
FIGURES_DIR = _PROJECT_ROOT / "figures"

# Utility function to get run-specific figure folder
def get_figure_dir(group, run):
    outdir = FIGURES_DIR / f"group{group}_run{run}"
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir

# Utility function to get run-specific figure folder
def get_estimation_dir(group, run):
    outdir = ESTIMATION_DIR / f"group{group}_run{run}"
    outdir.mkdir(parents=True, exist_ok=True)
    return outdir

def data_path(*parts) -> Path:
    """Build a path under the project data directory."""
    return DATA_DIR.joinpath(*parts)

def load_curve(h5_path):
    """Load one saved synthetic curve from HDF5 (path or str)."""
    p = Path(h5_path)
    if not p.is_file():
        # allow relative references under data/
        p = data_path( "synthetic Cr curves", h5_path)
    with h5py.File(p, "r") as f:
        return dict(
            t         = f["time"][:],
            theta0    = f["kinetic_params0"][:],
            contrast  = f["contrast"][:],
            coverage  = f["coverage"][:],
            theta_seq = f["kinetic_params_array"][:],
            T         = f["T_array"][:],
            P         = f["P_array"][:],
            R         = f["R_array"][:],
        )


def save_run_full(results, group, run, outdir, suffix="", extra_arrays=None):
    """
    Save PF outputs used for plotting with a consistent tag:
      group{group}_run{run}{suffix}.npz  (arrays)
      group{group}_run{run}{suffix}.json (shapes/meta)
    """
    import os, json
    import numpy as np


    tag = f"group{group}_run{run}"
    directory = os.path.join(outdir, tag)
    os.makedirs(directory, exist_ok=True)
    # Keys you said you return (with a couple of synonyms for safety)
    keys = [
        "t", "T", "P", "R",
        "contrast", "contrast_noisy",
        "K_state", "K0_state", "PF_est",
        "coverage_mean", "contrast_mean",
        "particles_hist", "particles0_hist",
        "coverage_particles", "Cr_particles",
        "weights", "ess"
    ]
    # Fallbacks (if your dict used older names)
    synonyms = {
        "weights": ["weights_TN"],
        "coverage_mean": ["C_mean"],
        "contrast_mean": ["Cr_mean"],
        "coverage_particles": ["coverage_PF"],
        "Cr_particles": ["Cr_PF"],
        "particles0_hist": ["particles0_hist"],  # keep for clarity
    }

    payload = {}
    for k in keys:
        v = results.get(k, None)
        if v is None and k in synonyms:
            for alt in synonyms[k]:
                if alt in results and results[alt] is not None:
                    v = results[alt]
                    break
        if v is not None:
            payload[k] = np.asarray(v)

    # <-- NEW: merge any extra arrays provided
    if extra_arrays:
        for k, v in extra_arrays.items():
            payload[k] = np.asarray(v)

    # Save arrays
    npz_path = os.path.join(directory, f"{tag}{suffix}.npz")
    np.savez_compressed(npz_path, **payload)

    # Minimal metadata (shapes) for quick inspection
    meta = {k: list(np.shape(v)) for k, v in payload.items()}
    json_path = os.path.join(directory, f"{tag}.json")
    with open(json_path, "w") as f:
        json.dump({"tag": tag, "group": group, "run": run, "shapes": meta}, f, indent=2)

    return {"npz": npz_path, "json": json_path}