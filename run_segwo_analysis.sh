#!/usr/bin/env bash
# Full pipeline: compute → save HDF5 → plot figures.
# Each "run" step is independent, so you can run them separately if you want to save time.

# ---------------------------------------------------------------------------
# COMPUTE
# ---------------------------------------------------------------------------
echo "=== [1/3] Computing: static orbits ==="
python run_analysis.py --run_flag static --boost_flag 0 # --quick_run
python run_analysis.py --run_flag static --boost_flag 1 # --quick_run

echo "****************************************************"
echo "=== [2/3] Computing: evolving orbits at t=30 days ==="
python run_analysis.py --run_flag evolving --time_eval 30 --boost_flag 0 # --quick_run
python run_analysis.py --run_flag evolving --time_eval 30 --boost_flag 1 # --quick_run

echo "****************************************************"
echo "=== [3/3] Computing: evolving orbits at t=0 days ==="
python run_analysis.py --run_flag evolving --time_eval 0 --boost_flag 0 # --quick_run
python run_analysis.py --run_flag evolving --time_eval 0 --boost_flag 1 # --quick_run

echo " "
echo "All done."