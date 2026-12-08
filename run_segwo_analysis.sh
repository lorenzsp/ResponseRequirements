echo "=== [1/2] Computing: static orbits ==="
# python run_analysis.py --run_flag static # --quick_run
python run_analysis_polsum.py --run_flag static #--quick_run 

echo "****************************************************"
echo "=== [2/2] Computing: evolving orbits at t=30 days ==="
# python run_analysis.py --run_flag evolving --time_eval 30 # --quick_run
python run_analysis_polsum.py --run_flag evolving --time_eval 30 #--quick_run 

echo " "
echo "All done."