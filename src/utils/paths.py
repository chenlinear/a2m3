import os

A2M3_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DATA_DIR = os.path.join(A2M3_DIR, "data")
RUNS_DIR = os.path.join(A2M3_DIR, "runs")
PLOTS_DIR = os.path.join(A2M3_DIR, "plots")
RESULTS_DIR = os.path.join(A2M3_DIR, "results")