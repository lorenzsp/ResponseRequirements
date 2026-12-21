# ResponseRequirements

![LISA orbits](lisa_orbit.png)

## Overview

This repository contains tools for studying how spacecraft orbit uncertainties and velocity-dependent response corrections affect the gravitational-wave response of the **Laser Interferometer Space Antenna (LISA)**. The analysis uses [SEGWO](https://gitlab.com/j2b.bayle/segwo) for response calculations and JaxGB for Galactic-binary waveforms.

The arXiv version of the [accompanying paper](#citation) contains an error in the velocity-response expressions. See [ResponseApprox.ipynb](ResponseApprox.ipynb) and the response implementations in this repository for the revised expressions, and [the boosted-response paper](https://arxiv.org/abs/2509.10038) for the underlying derivation.

## Single-link response, visualised

[Open the interactive animation](https://lorenzsp.github.io/ResponseRequirements/single_link/):
the physical origin of each term, with adjustable k, n, β_i and β_j.

[![Single-link animation](docs/single_link/preview.gif)](https://lorenzsp.github.io/ResponseRequirements/single_link/)

## Installation and data

For example, create a Python environment and install the main dependencies:

```bash
git clone https://github.com/lorenzsp/ResponseRequirements.git
cd ResponseRequirements
conda create -n resp -c conda-forge python=3.12
conda activate resp
pip install lisaorbits lisaconstants pytdi tqdm numpy Cython scipy jupyter ipython h5py matplotlib healpy corner eryn segwo==1.2 jaxgb==0.2.2
```

The pinned [requirements.txt](requirements.txt) is an environment snapshot, not a portable lock file: it includes a machine-specific local `packaging` path. The installation above has not been validated on every platform. Some plotting cells enable Matplotlib's `text.usetex` and require a working LaTeX installation; otherwise change that setting in the notebook.

The evolving-orbit analyses read `data/processed_trajectories.h5`, including trajectory realizations, velocities and one-way light-travel times. The analysis uses these existing trajectories; it does **not** run the orbit-determination simulation. Other HDF5 files are caches or outputs of particular analyses. Check file availability before running a notebook, since generated HDF5 files are generally ignored by Git and may not be present in a fresh checkout. Notebooks use relative paths: check the kernel working directory and adjust paths or run from the location specified in the notebook.

## Running the SEGWO analysis

From the repository root:

```bash
bash run_segwo_analysis.sh
```

The wrapper runs [run_analysis_polsum.py](run_analysis_polsum.py) for four static toy-orbit perturbation cases and for evolving orbits at 30 days. It evaluates response errors and a mismatch summed over both polarizations, and writes `results.h5` files under `segwo_results_polsum/`. The evolving run requires the trajectory file above. Full runs use 1,000 realizations and can be computationally expensive.

Individual runs can be configured, for example:

```bash
python run_analysis_polsum.py --run_flag static --quick_run --batch_size 50
python run_analysis_polsum.py --run_flag evolving --time_eval 30 --batch_size 50
```

`--quick_run` uses 100 realizations; `--batch_size` controls memory usage. Results are written to the same case directories as full runs, so a quick run can overwrite existing results. The CLI also lists `periodic_dev`, but the current script only sets up static and evolving orbits.

Use [SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) to load the computed results and make response-error and mismatch plots. Its paths are relative to `segwo_results_polsum/`. [UnifiedMismatchComparison.ipynb](UnifiedMismatchComparison.ipynb) independently computes the response-only SEGWO and Galactic-binary JaxGB comparison; its orbit-uncertainty comparison uses one perturbed realization.

### Metric conventions

The SEGWO mismatch in the current runner is summed over polarizations. The amplitude/phase plots select a TDI channel and polarization; the notebook contains both a **sky-normalized amplitude difference** (`boost_avg_rel_amp_error` / `strain2x_avg_rel_amp_error`) and a different **pointwise relative amplitude difference** (`boost_abs_error` / `strain2x_abs_error`). These metrics should not be interchanged. Phase errors subtract principal arguments without wrapping, so branch crossings can produce apparent differences near 2π.

The unified comparison and [MismatchJaxGB.ipynb](MismatchJaxGB.ipynb) are separate calculations with potentially different settings; the latter includes a path that replaces the inverse noise covariance with ones. Check the executed cells and weighting before comparing outputs. Mismatches alone do not establish parameter-estimation biases.

## Reproducing the paper figures

Activate the environment first (see [Installation and data](#installation-and-data)), then from the repository root:

```bash
conda activate resp
bash make_paper_plots.sh                  # regenerate all paper_plots/*.png
bash make_paper_plots.sh --skip-compute   # skip the SEGWO computation step
NB_TIMEOUT=7200 bash make_paper_plots.sh  # per-notebook timeout in seconds (default 3600)
PY=/path/to/env/bin/python bash make_paper_plots.sh   # or point at another env explicitly
```

[make_paper_plots.sh](make_paper_plots.sh) runs the notebooks with the **active** Python environment (resolved from `PATH`, overridable via `PY=`) using `python -m nbconvert --execute --inplace`, and first checks that the environment has all required modules — if you see `Missing modules in the active environment`, activate the right conda env. The kernel working directory is the notebook's own directory, so relative paths resolve correctly. If the SEGWO `results.h5` files are missing it first runs [run_segwo_analysis.sh](run_segwo_analysis.sh); pass `--skip-compute` to assume they exist. At the end it verifies that every figure written with `savefig` has both a `.png` and a `.md` companion in `paper_plots/` and fails otherwise.

| Figure in `paper_plots/` | Produced by |
| --- | --- |
| `static_orbit_perturbation_distributions.png` | [segwo_results_polsum/SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) (needs `segwo_results_polsum/static/*/results.h5`) |
| `evolving_orbit_perturbation_distributions.png` | [segwo_results_polsum/SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) (needs `segwo_results_polsum/30.0days_evolving/results.h5`) |
| `requirement_amplitude_phase_errors.png` | [segwo_results_polsum/SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) |
| `mismatch_vs_frequency.png` | [segwo_results_polsum/SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) |
| `response_evolution.png` | [ResponseEvolutionFigures.ipynb](ResponseEvolutionFigures.ipynb) |
| `response_timescale.png` | [ResponseEvolutionFigures.ipynb](ResponseEvolutionFigures.ipynb) |
| `mismatch_and_bias_vs_freq_SNR1000.png` | [MismatchBiasVsFreq.ipynb](MismatchBiasVsFreq.ipynb) |
| `unified_mismatch_all_computed.png` | [UnifiedMismatchComparison.ipynb](UnifiedMismatchComparison.ipynb) |
| `response_approximation_single_link.png` | [ResponseApprox.ipynb](ResponseApprox.ipynb) |

Each `.png` has a `.md` companion in `paper_plots/` with the plotted values in tabular form (mean/max or per-parameter values at reference frequencies). The `.md` files are static artifacts kept next to the figures — only [UnifiedMismatchComparison.ipynb](UnifiedMismatchComparison.ipynb) writes its own; the others are generated out of band from the notebooks' HDF5 caches (e.g. `paper_plots/mismatch_bias_vs_freq_SNR1000.h5`, `data/response_evolution_plot.h5`).

The two orbit figures used by the paper (`lisa_orbit.png`, `toy_orbit.png`) are not part of `make_paper_plots.sh`. They are produced as `lisa_orbit_.png` by [SimulationOutput.ipynb](SimulationOutput.ipynb) (repo root) and as `paper_plots/lisa_orbit_.png` / `paper_plots/toy_orbit_.png` by [old_version/PaperPlots.ipynb](old_version/PaperPlots.ipynb); when copying them into the paper, drop the trailing underscore to match the `\includegraphics` names in `main.tex`.

## Relation to the accompanying paper

The accompanying paper is maintained separately at [Citation](#citation). Its `paper_plots/` directory is populated from this repository. Mapping of paper figures to sections and to the code here:

| Paper figure (`main.tex` label) | File in paper's `paper_plots/` | Paper section | Repo source |
| --- | --- | --- | --- |
| `fig:static_orbit` | `toy_orbit.png` | §2.1 Toy Model Orbit Uncertainties | `old_version/PaperPlots.ipynb` (`toy_orbit_.png`, `StaticConstellation`) |
| `fig:static_residuals` | `static_orbit_perturbation_distributions.png` | §2.1 | `segwo_results_polsum/SegwoPlots.ipynb` |
| `fig:evolving_orbit` | `lisa_orbit.png` | §2.2 Realistic Orbit Uncertainties | `SimulationOutput.ipynb` (`lisa_orbit_.png`) |
| `fig:evolving_residuals` | `evolving_orbit_perturbation_distributions.png` | §2.2 | `segwo_results_polsum/SegwoPlots.ipynb` |
| `fig:single_link_response_terms` | `response_approximation_single_link.png` | §2.3 LISA Response | `ResponseApprox.ipynb` |
| `fig:response_evolution` | `response_evolution.png` | §2.3 | `ResponseEvolutionFigures.ipynb` |
| `fig:amplitude_phase_errors` | `requirement_amplitude_phase_errors.png` | §3.1 Amplitude and Phase Errors in the Response | `segwo_results_polsum/SegwoPlots.ipynb` |
| `fig:mismatch_response_model` | `mismatch_vs_frequency.png` | §3.2 Dissecting the Impact of Orbit Uncertainties | `segwo_results_polsum/SegwoPlots.ipynb` |
| `fig:mismatch_response_vs_gb` | `unified_mismatch_all_computed.png` | §3.3 Galactic Binary Mismodeling vs Orbit Uncertainties | `UnifiedMismatchComparison.ipynb` |
| `fig:mismatch_bias` | `mismatch_and_bias_vs_freq_SNR1000.png` | §3.4 Parameter Estimation with Velocity Mismodeling | `MismatchBiasVsFreq.ipynb` |
| `fig:response_time_scale` | `response_timescale.png` | Appendix: Response Timescale | `ResponseEvolutionFigures.ipynb` |

The mismatch metric is defined in §2.4 (Metrics) of the paper; the response model terms in §2.3 correspond to the decomposition explored in [ResponseApprox.ipynb](ResponseApprox.ipynb) and implemented in [segwo_utils.py](segwo_utils.py) / [boosted_jaxgb.py](boosted_jaxgb.py).

## Current notebooks and scripts

Paths below are relative to the repository root. Notebooks can contain computationally expensive cells, cached results and locally configured output paths; inspect their configuration before running them.

### Main analysis

| File | Purpose |
| --- | --- |
| [run_segwo_analysis.sh](run_segwo_analysis.sh) | Runs the static and 30-day evolving SEGWO analyses. |
| [make_paper_plots.sh](make_paper_plots.sh) | Executes the figure notebooks in order and regenerates `paper_plots/*.png` (see [Reproducing the paper figures](#reproducing-the-paper-figures)). |
| [run_analysis_polsum.py](run_analysis_polsum.py) | Computes batched orbit-perturbation and velocity-mismodeling response errors and polarization-summed mismatches; saves HDF5 results. |
| [segwo_utils.py](segwo_utils.py) | Shared orbit interpolation, perturbation, boosted link-response, TDI response, covariance and error utilities. |
| [boosted_jaxgb.py](boosted_jaxgb.py) | Implements `JaxGBFull`, a JaxGB-based Galactic-binary response with first-order velocity corrections. |
| [plot_utils.py](plot_utils.py) | Plotting helpers for orbit geometry, response maps, errors, residuals and mismatches. |
| [test_nonrel_models.py](test_nonrel_models.py) | Diagnostic comparison of the original JaxGB and `JaxGBFull` nonrelativistic responses. |
| [ResponseApprox.ipynb](ResponseApprox.ipynb) | Derives and explores the single-link response terms and their approximations, with numerical comparisons. |
| [ResponseEvolutionFigures.ipynb](ResponseEvolutionFigures.ipynb) | Computes time-frequency response evolution and characteristic timescales and generates figures. |
| [MismatchJaxGB.ipynb](MismatchJaxGB.ipynb) | Explores Galactic-binary mismatches between velocity-corrected and nonrelativistic models, including orbit comparisons. |
| [MismatchBiasVsFreq.ipynb](MismatchBiasVsFreq.ipynb) | Sky-pixel mismatch sweep and Fisher-based bias-over-sigma vs frequency at SNR=1000 for a Galactic binary; caches results to `paper_plots/*.h5` and produces the combined mismatch/bias figure. |
| [SimulationOutput.ipynb](SimulationOutput.ipynb) | Loads the Monte Carlo trajectory realizations, computes perturbation residuals and orientation statistics, and plots the realistic orbit figure. |
| [UnifiedMismatchComparison.ipynb](UnifiedMismatchComparison.ipynb) | Computes and compares SEGWO response-only and JaxGB Galactic-binary mismatches for velocity and orbit deviations. |
| [segwo_results_polsum/SegwoPlots.ipynb](segwo_results_polsum/SegwoPlots.ipynb) | Loads polarization-summed SEGWO results and plots orbit residuals, response errors and mismatches. |

### Supplementary studies: `extra/`

| File | Purpose |
| --- | --- |
| [extra/SEGWO_Analysis.ipynb](extra/SEGWO_Analysis.ipynb) | Interactive walkthrough of orbit perturbations, response errors and mismatch calculations. |
| [extra/ImpactArmlengthVariation.ipynb](extra/ImpactArmlengthVariation.ipynb) | Compares strain sensitivity and signal/noise covariance for nominal and perturbed arm lengths. |
| [extra/TimeFrequencySensitivity.ipynb](extra/TimeFrequencySensitivity.ipynb) | Explores sensitivity and response requirements as functions of time, frequency, sky position and arm length. |
| [extra/gb_mismatch.py](extra/gb_mismatch.py) | Computes and plots Galactic-binary mismatch comparisons for nominal and perturbed orbits; configured for 30 days. |
| [extra/gb_mcmc.py](extra/gb_mcmc.py) | Sets up Eryn MCMC analyses for Galactic-binary templates; configured for 365 days and expects a corresponding GB mismatch file. |
| [extra/waldemar_simulation_parameters.py](extra/waldemar_simulation_parameters.py) | Plots histograms of sampled orbit-simulation parameters from the trajectory HDF5 file. |

The supplementary Python scripts use paths relative to the repository root and import root-level modules. For example, on a Unix shell, `PYTHONPATH=. python extra/gb_mismatch.py` runs the 30-day mismatch script. Inspect its inputs, runtime and output paths before running; the 30-day output does not satisfy the 365-day input expected by `gb_mcmc.py` without adapting the configuration.

## Citation

If you use this code or data in your research, please cite the following paper:

**BibTeX entry:**
```bibtex
@article{Speri:2026itd,
    author = {Speri, Lorenzo and Hartwig, Olaf and Martens, Waldemar and Jennrich, Oliver and Joffre, Eric and Armano, Michele and Hewitson, Martin and L{\"u}tzgendorf, Nora},
    title = "{Impact of Spacecraft Orbit Uncertainties and Velocity Mismodeling on the LISA Gravitational-Wave Response}",
    eprint = "2607.01318",
    archivePrefix = "arXiv",
    primaryClass = "gr-qc",
    month = "7",
    year = "2026"
}
```

## Contact
For questions or feedback, please contact [Lorenzo Speri](https://github.com/lorenzsp) or raise an issue.
