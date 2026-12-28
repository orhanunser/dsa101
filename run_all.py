"""Rebuild every result, table and figure of the paper from the three raw CSV files:  python run_all.py"""
import importlib
import sys
import time
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)
STEPS = ["step1_build_data", "step2_plateau", "step3_pca_clusters", "step4_anomalies", "step5_correlations",
         "step6_model_shap", "step7_robustness", "step8_figures", "step9_tables"]

if __name__ == "__main__":
    t0 = time.time()
    for s in STEPS:
        print(f"\n===== {s} =====")
        importlib.import_module(s).main()
    print(f"\nDone in {time.time() - t0:.0f} s. See results/ and figures/.")
