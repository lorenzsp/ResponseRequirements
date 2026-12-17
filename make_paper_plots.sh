#!/usr/bin/env bash
# make_paper_plots.sh — regenerate all paper_plots/*.png figures.
#
# Pipeline:
#   0. (optional, heavy) compute SEGWO perturbation results via run_segwo_analysis.sh
#   1. segwo_results_polsum/SegwoPlots.ipynb  -> static/evolving perturbation distributions,
#      requirement_amplitude_phase_errors.png, mismatch_vs_frequency.png
#   2. ResponseEvolutionFigures.ipynb         -> response_evolution.png, response_timescale.png
#   3. MismatchBiasVsFreq.ipynb               -> mismatch_and_bias_vs_freq_SNR1000.png
#   4. UnifiedMismatchComparison.ipynb        -> unified_mismatch_all_computed.png
#   5. ResponseApprox.ipynb                   -> response_approximation_single_link.png
#
# Every savefig plot above must have a matching .md companion in paper_plots
# (checked at the end of this script).
#
# Usage:
#   bash make_paper_plots.sh              # run everything
#   bash make_paper_plots.sh --skip-compute   # skip step 0 even if results are missing
#   NB_TIMEOUT=7200 bash make_paper_plots.sh  # per-notebook timeout in seconds (default 3600)

set -euo pipefail

REPO="/Users/lorenzo.speri/GitHub/ResponseRequirements"
PY="${PY:-/opt/miniconda3/bin/python}"
JUPYTER="${JUPYTER:-/opt/miniconda3/bin/jupyter}"
NB_TIMEOUT="${NB_TIMEOUT:-3600}"
SKIP_COMPUTE=0
for arg in "$@"; do
    case "$arg" in
        --skip-compute) SKIP_COMPUTE=1 ;;
    esac
done

cd "$REPO"
mkdir -p paper_plots

run_nb() {
    # Execute a notebook in place. nbconvert runs the kernel with cwd = the
    # notebook's own directory, so relative paths (../paper_plots, ../data)
    # inside the notebooks resolve correctly.
    local nb="$1"
    echo "=============================================================="
    echo "Executing: $nb"
    "$JUPYTER" nbconvert --to notebook --execute --inplace \
        --ExecutePreprocessor.timeout="$NB_TIMEOUT" "$nb"
}

# ── Step 0: SEGWO perturbation simulations (only if results are missing) ──
STATIC_RES="segwo_results_polsum/static/arm1_rot0.0_trans0.0/results.h5"
EVOLV_RES="segwo_results_polsum/30.0days_evolving/results.h5"
if [ "$SKIP_COMPUTE" -eq 0 ] && { [ ! -f "$STATIC_RES" ] || [ ! -f "$EVOLV_RES" ]; }; then
    echo "=============================================================="
    echo "Computing SEGWO perturbation results (run_segwo_analysis.sh)"
    bash run_segwo_analysis.sh
else
    echo "Skipping SEGWO computation (results present or --skip-compute)."
fi

# ── Step 1: SEGWO paper plots (4 figures) ──────────────────────────────────
run_nb "segwo_results_polsum/SegwoPlots.ipynb"

# ── Step 2: response evolution + timescale ─────────────────────────────────
run_nb "ResponseEvolutionFigures.ipynb"

# ── Step 3: mismatch & bias vs frequency (SNR=1000) ───────────────────────
run_nb "MismatchBiasVsFreq.ipynb"

# ── Step 4: unified mismatch comparison ────────────────────────────────────
run_nb "UnifiedMismatchComparison.ipynb"

# ── Step 5: single-link response approximation ─────────────────────────────
run_nb "ResponseApprox.ipynb"


# ── Final check: every savefig paper plot has a .png and a .md companion ──
PAPER_PLOTS=(
    static_orbit_perturbation_distributions
    evolving_orbit_perturbation_distributions
    requirement_amplitude_phase_errors
    mismatch_vs_frequency
    response_evolution
    response_timescale
    mismatch_and_bias_vs_freq_SNR1000
    unified_mismatch_all_computed
    response_approximation_single_link
)
MISSING=0
for p in "${PAPER_PLOTS[@]}"; do
    for ext in png md; do
        if [ ! -f "paper_plots/$p.$ext" ]; then
            echo "MISSING: paper_plots/$p.$ext"
            MISSING=1
        fi
    done
done
if [ "$MISSING" -ne 0 ]; then
    echo "ERROR: some paper plots lack a .png or .md companion (see above)." >&2
    exit 1
fi

echo "=============================================================="
echo "Done. Paper plots in: $REPO/paper_plots"
ls -la paper_plots/*.png paper_plots/*.md
