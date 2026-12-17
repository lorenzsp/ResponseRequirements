"""
Compute-only script: perturbation analysis for the SEGWO response.

Variant of run_analysis.py where the mismatch metric sums over the
polarization axis (last axis of strain2x, size 2), so mismatch has shape
(N, F, P) instead of (N, F, P, 2).

Loads or generates orbits, draws N perturbed realisations, computes the
strain-to-TDI mixing matrix and its errors, then saves everything to an
HDF5 file.  No figures are produced here; run plot_analysis.py afterwards.

The N perturbed realisations are processed in batches (controlled by
``--batch_size``) to keep memory usage bounded.  The HDF5 output structure
is identical whether batching is used or not — batching only changes the
internal computation order, not the results.

Theory
------
The mismatch metric follows Eq. (10) of main.tex:

    M = |1 - <a|b> / sqrt(<a|a> <b|b>)|

where the inner product is <a|b> = 4 Re ∫ df  a*(f) C⁻¹(f) b(f),
with C(f) the AET noise covariance (Sec. 3.3 of main.tex).  The strain-to-TDI
mixing matrix (strain2x) is built from the single-link response
G = G_stat + G_red + G_pa1 + G_pa2 + G_defl + G_sc (Eqs. 5–10 of main.tex)
composed with the TDI link-to-AET mixing matrix.

Usage
-----
    python run_analysis_polsum.py --run_flag static
    python run_analysis_polsum.py --run_flag static --batch_size 50
    python run_analysis_polsum.py --run_flag evolving --time_eval 15
    python run_analysis_polsum.py --run_flag periodic_dev --time_eval 0
    python run_analysis_polsum.py --run_flag static --quick_run   # N=100, batch_size=100
"""

import argparse
import os
import matplotlib.pyplot as plt
import h5py
import healpy as hp
import numpy as np
from tqdm import trange

from lisaorbits import StaticConstellation
from lisaconstants import c
from lisaconstants.indexing import LINKS
from pytdi.michelson import X2_ETA, Y2_ETA, Z2_ETA

from segwo_utils import (InterpolatedOrbits, compute_strain2x, compute_covariance,
                         compute_violation_ratios, get_static_variation, compute_orientation)

np.random.seed(2601)


# ---------------------------------------------------------------------------
# Frequency grid
# ---------------------------------------------------------------------------
# Log-spaced grid from 1e-4 Hz to 1 Hz, with denser sampling above 1e-2 Hz.
f = np.logspace(-4, -2., 10)
f = np.append(f, np.logspace(-2., 0., 140))
f = np.unique(np.sort(f))

# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
parser = argparse.ArgumentParser(description="SEGWO Analysis — Compute Only (polarization-summed mismatch)")
parser.add_argument('--run_flag', type=str, default='static',
                    choices=['static', 'periodic_dev', 'evolving'],
                    help="Orbit type to use.")
parser.add_argument('--time_eval', type=float, default=0.0,
                    help="Evaluation epoch (days); relevant for evolving runs.")
parser.add_argument('--quick_run', action='store_true',
                    help="If set, run a quick test with N=100 perturbations.")
parser.add_argument('--batch_size', type=int, default=250,
                    help="Number of perturbed realisations processed per batch. "
                         "Lower values reduce peak memory at the cost of more Python-level iterations. "
                         "Default 100 keeps peak memory around 6 GB for the nominal grid.")
args = parser.parse_args()

run_flag = args.run_flag
array_ltts = np.asarray([args.time_eval * 86400])
batch_size = args.batch_size
print(f"run_flag: {run_flag}  |  time_eval: {args.time_eval} days  |  batch_size: {batch_size}")

# ---------------------------------------------------------------------------
# Orbit setup
# ---------------------------------------------------------------------------
if run_flag == 'static':
    N = 1000
    orbits = StaticConstellation.from_armlengths(2.5e9, 2.5e9, 2.5e9)

if run_flag == 'evolving':
    H5_PATH = "data/processed_trajectories_latest30days.h5"

    with h5py.File(H5_PATH, "r") as ds:
        t_orb_dataset   = ds["t_interp"][()]
        x_orb_dataset   = ds["spacecraft_positions"][()]
        v_orb_dataset   = ds["spacecraft_velocities"][()]
        ltts_dataset    = ds['owlt_12_23_31_13_32_21'][()]

        # nominal 
        x_nom    = ds["nominal_spacecraft_positions"][()]        # (T, 3, 3)
        v_nom    = ds["nominal_spacecraft_velocities"][()]      # (T, 3, 3)
        ltts_nom = ds["nominal_owlt_12_23_31_13_32_21"][()]      # (T, 6)

    t_orb        = t_orb_dataset
    x_orb        = x_nom
    v_orb        = v_nom
    ltts_median  = ltts_nom

    realizations = x_orb_dataset.shape[0]
    N            = 1000
    print(f"Number of realizations available: {realizations}")
    orbits = InterpolatedOrbits(t_orb, x_orb,
                                spacecraft_velocities=v_orb,
                                ltts=ltts_median,
                                interp_order=3)

if args.quick_run:
    N = 100  # Limit the number of perturbations for a quick run

# Ensure batch_size does not exceed N
batch_size = min(batch_size, N)
n_batches = int(np.ceil(N / batch_size))
print(f"N = {N}  |  batch_size = {batch_size}  |  n_batches = {n_batches}")

# ---------------------------------------------------------------------------
# Nominal orbit quantities
# ---------------------------------------------------------------------------
ltts      = orbits.compute_ltt(t=array_ltts)
positions = orbits.compute_position(t=array_ltts)
velocities = orbits.compute_velocity(t=array_ltts)
print(f"Nominal ltts shape: {ltts.shape}  |  positions shape: {positions.shape}  |  velocities shape: {velocities.shape}")

# ---------------------------------------------------------------------------
# HEALPix sky grid
# ---------------------------------------------------------------------------
nside        = 6
npix         = hp.nside2npix(nside)
thetas, phis = hp.pix2ang(nside, np.arange(npix))
betas, lambs = np.pi / 2 - thetas, phis

# ---------------------------------------------------------------------------
# Nominal strain-to-TDI matrix and noise covariance
# ---------------------------------------------------------------------------
# The nominal response strain2x_nominal has shape (1, F, P, 3, 2):
#   (time, frequency, sky-pixel, TDI-channel, polarization)
print("Computing nominal strain2x …")
strain2x_nominal = compute_strain2x(f, betas, lambs, ltts, positions, velocities=velocities)
print(f"strain2x_nominal shape: {strain2x_nominal.shape}")

# AET noise covariance, shape (F, P, 3, 3) — same for all sky pixels
cov_AET = compute_covariance(f, ltts)[:, :, np.newaxis, :, :]  # added axis for sky pixels
inv_cov_AET = np.linalg.inv(cov_AET)
print(f"cov_AET shape: {cov_AET.shape}")

# --- Consistency checks (boost vs. stationary) ---------------------------
strain2x_check_v0 = compute_strain2x(f, betas, lambs, ltts, positions, velocities=velocities * 0.0)
strain2x_check_baghi = compute_strain2x(f, betas, lambs, ltts, positions, velocities=None)
check = np.abs(1 - np.abs(strain2x_check_v0.conj() * strain2x_check_baghi)
               / (np.abs(strain2x_check_baghi) * np.abs(strain2x_check_v0)))
print("Test against Baghi:", check[~np.isnan(check)].max(), check[~np.isnan(check)].mean())
rel_diff_resp = np.abs(1 - np.abs(strain2x_check_v0.conj() * strain2x_nominal)
                       / (np.abs(strain2x_nominal) * np.abs(strain2x_check_v0)))
print("Relative difference in response from boosted:",
      rel_diff_resp[~np.isnan(rel_diff_resp)].max(), rel_diff_resp[~np.isnan(rel_diff_resp)].mean())

# Mismatch between boosted and non-boosted nominal response (Eq. 10, main.tex)
# Inner product: <a|b> = 4 Re  a* C⁻¹ b   (summed over TDI channels AND polarizations)
# Output shape: (1, F, P) — polarization axis summed over
A_A = 4 * np.einsum("ijklm,ijklr,ijkrm->ijk", np.conj(strain2x_check_v0), inv_cov_AET, strain2x_check_v0).real
A_B = 4 * np.einsum("ijklm,ijklr,ijkrm->ijk", np.conj(strain2x_check_v0), inv_cov_AET, strain2x_nominal).real
B_B = 4 * np.einsum("ijklm,ijklr,ijkrm->ijk", np.conj(strain2x_nominal), inv_cov_AET, strain2x_nominal).real
mismatch_boost = np.abs(1 - A_B / (B_B * A_A) ** 0.5)  # (1, F, P)

# --- Error metrics for boost vs. non-boosted response --------------------
# Same metrics as the orbit-perturbation errors, but comparing the boosted
# nominal response against the stationary (v=0) response.  Shapes: (1, F, P, 3, 2).
denom_boost = np.sqrt(
    np.abs(strain2x_check_v0 * np.conj(strain2x_check_v0))
    * np.abs(strain2x_nominal * np.conj(strain2x_nominal))
)
mask_boost = denom_boost > 0.0

boost_abs_error = np.zeros_like(strain2x_nominal, dtype=float)
boost_abs_error[mask_boost] = np.abs(
    1 - np.abs(strain2x_nominal) / np.abs(strain2x_check_v0)
)[mask_boost]

boost_avg_rel_amp_error = np.zeros_like(strain2x_nominal, dtype=float)
boost_avg_rel_amp_error[mask_boost] = (
    np.abs(np.abs(strain2x_nominal) - np.abs(strain2x_check_v0))
    / np.average(np.abs(strain2x_nominal), axis=2)[:, :, np.newaxis, :, :]
)[mask_boost]

boost_angle_error = np.zeros_like(strain2x_nominal, dtype=float)
boost_angle_error[mask_boost] = np.abs(
    np.angle(strain2x_nominal) - np.angle(strain2x_check_v0)
)[mask_boost]

# ---------------------------------------------------------------------------
# Perturbation parameters (one case; extend the list to run multiple)
# ---------------------------------------------------------------------------
# Each dict defines a perturbation scenario applied to the static constellation:
#   armlength_error   — std of Gaussian perturbation to each arm length [m]
#   rotation_error    — std of rigid-body rotation, expressed as equivalent
#                       displacement at the constellation radius [m]
#   translation_error — std of rigid-body translation [m]
# See Sec. 2.1 (Toy Model Orbit Uncertainties) of main.tex.
perturbation_params = [
    {"arm_lengths": [2.5e9, 2.5e9, 2.5e9],
     "armlength_error": 1,
     "rotation_error": 0.0,
     "translation_error": 0.0},
    {"arm_lengths": [2.5e9, 2.5e9, 2.5e9],
     "armlength_error": 0.0,
     "rotation_error": 50e3,
     "translation_error": 0.0},
    {"arm_lengths": [2.5e9, 2.5e9, 2.5e9],
     "armlength_error": 0.0,
     "rotation_error": 0.0,
     "translation_error": 50e3},
    {"arm_lengths": [2.5e9, 2.5e9, 2.5e9],
     "armlength_error": 0.3,
     "rotation_error": 50e3 * 3e-3,
     "translation_error": 10e3},
]

if run_flag == 'evolving':
    perturbation_params = perturbation_params[:1]
    std_time   = f"{array_ltts[0] / 86400}days_"
    output_dirs = [f"segwo_results_polsum/{std_time}"]
else:
    output_dirs = ["segwo_results_polsum/", "segwo_results_polsum/", "segwo_results_polsum/", "segwo_results_polsum/"]

# ---------------------------------------------------------------------------
# Main loop over perturbation cases
# ---------------------------------------------------------------------------
for output_dir, params in zip(output_dirs, perturbation_params):
    if run_flag == 'static':
        name_suffix = f"/arm{params['armlength_error']}_rot{params['rotation_error']}_trans{params['translation_error']}"
    else:
        name_suffix = ''
    output_dir += run_flag + name_suffix + "/"
    print("=" * 60)
    print(f"Perturbation params : {params}")
    print(f"Output directory    : {output_dir}")
    os.makedirs(output_dir, exist_ok=True)

    # --- Storage for per-perturbation quantities (small) ------------------
    # These are cheap to keep in memory for all N.
    perturbed_ltt       = np.zeros((N, 6))
    perturbed_positions = np.zeros((N, 3, 3))
    perturbed_velocities = np.zeros((N, 3, 3))

    # --- Storage for batched error metrics ---------------------------------
    # mismatch has shape (N, F, P) — the TDI-channel axis (size 3) AND the
    # polarization axis (size 2) are both summed over in the einsum, so neither
    # is present in the mismatch array.
    # The max-based error metrics have shape (F, P, 3, 2) — we keep a running max.
    n_freq, n_pix = strain2x_nominal.shape[1], strain2x_nominal.shape[2]
    mismatch_all = np.zeros((N, n_freq, n_pix))  # (N, F, P)
    # Running max over perturbations for the three error metrics
    strain2x_angle_error_max = None  # (F, P, 3, 2)
    strain2x_abs_error_max   = None  # (F, P, 3, 2)
    strain2x_avg_rel_amp_error_max = None  # (F, P, 3, 2)

    # --- Batched loop over perturbations -----------------------------------
    for batch_idx in trange(n_batches, desc="Batches"):
        i_start = batch_idx * batch_size
        i_end   = min(i_start + batch_size, N)
        b       = i_end - i_start  # actual batch size (last batch may be smaller)

        # Draw perturbed realisations for this batch
        batch_ltt  = np.zeros((b, 6))
        batch_pos  = np.zeros((b, 3, 3))
        batch_vel  = np.zeros((b, 3, 3))

        for j in trange(b, desc=f"  Perturbations (batch {batch_idx + 1}/{n_batches})", leave=False):
            i = i_start + j
            if run_flag == 'static':
                po = get_static_variation(
                    arm_lengths=params["arm_lengths"],
                    armlength_error=params["armlength_error"],
                    rotation_error=params["rotation_error"],
                    translation_error=params["translation_error"],
                )
            if run_flag == 'evolving':
                po = InterpolatedOrbits(
                    t_orb_dataset,
                    x_orb_dataset[i],
                    spacecraft_velocities=v_orb_dataset[i],
                    ltts=ltts_dataset[i],
                    interp_order=3,
                )

            batch_ltt[j]  = po.compute_ltt(t=array_ltts)
            batch_pos[j]  = po.compute_position(t=array_ltts)
            batch_vel[j]  = po.compute_velocity(t=array_ltts)

        # Store orbit-level arrays for all perturbations
        perturbed_ltt[i_start:i_end]       = batch_ltt
        perturbed_positions[i_start:i_end] = batch_pos
        perturbed_velocities[i_start:i_end] = batch_vel

        # --- Compute strain2x for this batch only ---------------------------
        # This is the memory-critical call. Processing b << N keeps peak memory bounded.
        # strain2x_batch shape: (b, F, P, 3, 2)
        print(f"  Batch {batch_idx + 1}/{n_batches}: computing strain2x for {b} perturbations …")
        strain2x_batch = compute_strain2x(
            f, betas, lambs,
            batch_ltt, batch_pos,
            velocities=batch_vel,
        )

        # --- Mismatch metric (Eq. 10, main.tex) ----------------------------
        # <a|b> = 4 Re  a* C⁻¹ b   — computed per perturbation
        # A_A = <pert|pert>, A_B = <pert|nom>, B_B = <nom|nom>  (B_B is constant)
        # Polarization axis (m) is summed over: output shape (b, F, P)
        A_A_b = 4 * np.einsum("ijklm,ijklr,ijkrm->ijk",
                              np.conj(strain2x_batch), inv_cov_AET, strain2x_batch).real
        A_B_b = 4 * np.einsum("ijklm,ijklr,ijkrm->ijk",
                              np.conj(strain2x_batch), inv_cov_AET, strain2x_nominal).real
        mismatch_b = np.abs(1 - A_B_b / (B_B * A_A_b) ** 0.5)  # (b, F, P)
        mismatch_all[i_start:i_end] = mismatch_b

        # --- Amplitude and phase error metrics ------------------------------
        # Broadcasting strain2x_nominal (1, F, P, 3, 2) against batch (b, F, P, 3, 2)
        denom = np.sqrt(
            np.abs(strain2x_batch * np.conj(strain2x_batch))
            * np.abs(strain2x_nominal * np.conj(strain2x_nominal))
        )
        mask = denom > 0.0

        rel_amp_b = np.zeros_like(strain2x_batch, dtype=float)
        rel_amp_b[mask] += np.abs(1 - np.abs(strain2x_batch) / np.abs(strain2x_nominal))[mask]

        avg_rel_amp_b = np.zeros_like(strain2x_batch, dtype=float)
        avg_rel_amp_b[mask] += (
            np.abs(np.abs(strain2x_batch) - np.abs(strain2x_nominal))
            / (np.average(np.abs(strain2x_nominal), axis=2)[:, :, np.newaxis, :, :])
        )[mask]

        phase_diff_b = np.zeros_like(strain2x_batch, dtype=float)
        phase_diff_b[mask] += np.abs(np.angle(strain2x_batch) - np.angle(strain2x_nominal))[mask]

        # Running max over the perturbation axis (axis=0 of the batch)
        batch_angle_max = np.max(phase_diff_b, axis=0)       # (F, P, 3, 2)
        batch_abs_max   = np.max(rel_amp_b, axis=0)           # (F, P, 3, 2)
        batch_avg_max   = np.max(avg_rel_amp_b, axis=0)       # (F, P, 3, 2)

        if strain2x_angle_error_max is None:
            strain2x_angle_error_max = batch_angle_max
            strain2x_abs_error_max   = batch_abs_max
            strain2x_avg_rel_amp_error_max = batch_avg_max
        else:
            strain2x_angle_error_max = np.maximum(strain2x_angle_error_max, batch_angle_max)
            strain2x_abs_error_max   = np.maximum(strain2x_abs_error_max, batch_abs_max)
            strain2x_avg_rel_amp_error_max = np.maximum(strain2x_avg_rel_amp_error_max, batch_avg_max)

        # Free batch memory explicitly
        del strain2x_batch, A_A_b, A_B_b, mismatch_b, rel_amp_b, avg_rel_amp_b, phase_diff_b

    # --- Residuals and statistics (computed once, after all batches) -------
    ltt_residuals      = perturbed_ltt - ltts
    position_residuals = perturbed_positions - positions
    velocity_residuals = perturbed_velocities - velocities
    for i in range(6):
        print(f"  ltt std  link {LINKS[i]}: {np.std(ltt_residuals[:, i]) * c:.2e} m")
    for i in range(3):
        print(f"  pos std  SC{i + 1}      : {np.std(position_residuals[:, i]) / 1e3:.2e} km")
    for i in range(3):
        print(f"  vel std  SC{i + 1}      : {np.std(velocity_residuals[:, i]) / 1e3:.2e} km")

    # Final error metrics (max over all N perturbations)
    strain2x_angle_error       = strain2x_angle_error_max       # (F, P, 3, 2)
    strain2x_abs_error         = strain2x_abs_error_max         # (F, P, 3, 2)
    strain2x_avg_rel_amp_error = strain2x_avg_rel_amp_error_max # (F, P, 3, 2)
    mismatch                   = mismatch_all                  # (N, F, P)

    # --- Save to HDF5 (identical structure to non-batched version) ---------
    hdf5_path = os.path.join(output_dir, "results.h5")
    print(f"Saving results to {hdf5_path} …")
    with h5py.File(hdf5_path, "w") as hf:
        # Metadata
        meta = hf.create_group("metadata")
        meta.attrs["run_flag"]         = run_flag
        meta.attrs["time_eval_days"]   = args.time_eval
        meta.attrs["nside"]            = nside
        meta.attrs["npix"]             = npix
        meta.attrs["N_perturbations"]  = N
        meta.attrs["batch_size"]       = batch_size
        meta.attrs["armlength_error"]  = params["armlength_error"]
        meta.attrs["rotation_error"]   = params["rotation_error"]
        meta.attrs["translation_error"]= params["translation_error"]
        meta.create_dataset("frequencies", data=f)
        meta.create_dataset("betas",       data=betas)
        meta.create_dataset("lambs",       data=lambs)

        # Nominal
        nom = hf.create_group("nominal")
        nom.create_dataset("strain2x_real",  data=np.real(strain2x_nominal))
        nom.create_dataset("strain2x_imag",  data=np.imag(strain2x_nominal))
        nom.create_dataset("mismatch_boost", data=mismatch_boost)
        nom.create_dataset("boost_abs_error",         data=boost_abs_error)
        nom.create_dataset("boost_angle_error",       data=boost_angle_error)
        nom.create_dataset("boost_avg_rel_amp_error", data=boost_avg_rel_amp_error)
        barycenter_nom = np.mean(positions, axis=1)
        sc1_sc2_nom = positions[:, 0] - positions[:, 1]
        sc2_sc3_nom = positions[:, 1] - positions[:, 2]
        normal_nom = np.linalg.cross(sc2_sc3_nom, sc1_sc2_nom)
        normal_nom = normal_nom / np.linalg.norm(normal_nom, axis=1)[:, None]
        yaw_nom, tilt_nom, roll_nom = compute_orientation(positions)

        # Perturbed samples
        pert = hf.create_group("perturbed")
        pert.create_dataset("ltt_residuals",      data=ltt_residuals)
        pert.create_dataset("position_residuals", data=position_residuals)
        barycenter_per = np.mean(perturbed_positions, axis=1)
        sc1_sc2_per = perturbed_positions[:, 0] - perturbed_positions[:, 1]
        sc2_sc3_per = perturbed_positions[:, 1] - perturbed_positions[:, 2]
        normal_per = np.linalg.cross(sc2_sc3_per, sc1_sc2_per)
        normal_per = normal_per / np.linalg.norm(normal_per, axis=1)[:, None]
        yaw_per, tilt_per, roll_per = compute_orientation(perturbed_positions)

        # Error metrics
        err = hf.create_group("errors")
        err.create_dataset("strain2x_abs_error",         data=strain2x_abs_error)
        err.create_dataset("strain2x_angle_error",       data=strain2x_angle_error)
        err.create_dataset("strain2x_avg_rel_amp_error", data=strain2x_avg_rel_amp_error)
        err.create_dataset("mismatch", data=mismatch)
        # Angle between nominal and perturbed constellation normals
        # = sqrt(2|1 - cos φ|) ≈ φ for small angles
        angle = (2 * np.abs(1 - np.sum(normal_nom * normal_per, axis=1))) ** 0.5
        err.create_dataset("angle", data=angle)

        err.create_dataset("yaw_difference",  data=yaw_per - yaw_nom)
        err.create_dataset("tilt_difference", data=tilt_per - tilt_nom)
        err.create_dataset("roll_difference", data=roll_per - roll_nom)

    print(f"Results saved to {hdf5_path}")

    # --- Diagnostic plot: mismatch due to velocity boost -------------------
    plt.figure(figsize=(12, 5))
    plt.contourf(np.arange(npix), f, np.log10(mismatch_boost[0, :, :]))
    plt.yscale('log')
    plt.colorbar(label='log10 Mismatch due to boost (pol-summed)')
    plt.xlabel('Sky pixel index')
    plt.ylabel('Frequency (Hz)')
    plt.title('Mismatch between boosted and non-boosted response (polarization-summed)')
    plt.savefig(os.path.join(output_dir, "mismatch_boost.png"))
    plt.close()
