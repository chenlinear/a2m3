# python ~/a2m3/steps/step_06_success_rate.py

import os
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.read_json import read_json
from src.utils.paths import RUNS_DIR

def analyze_failed_simulations(config_path):
    run_name, path, number_of_simulations_per_chunk, number_of_chunks, _, _, _ = read_json(config_path)

    dataset_density_dir = os.path.join(path, "runs", run_name, "dataset_density")

    def get_success_rate(chunk_id):
        dataset_density_path = os.path.join(dataset_density_dir, f"{chunk_id}.parquet")
        dataset_density = pd.read_parquet(dataset_density_path, columns=["simulation_id"])
        chunk_success_rate = len(dataset_density) / number_of_simulations_per_chunk
        return chunk_success_rate

    max_workers = min(os.cpu_count() or 1, 32)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        chunk_success_rates = list(executor.map(get_success_rate, range(number_of_chunks)))

    success_rate = np.mean(chunk_success_rates)
    print(f"Success Rate of {config_path} is {success_rate:.2%}")

if __name__ == "__main__":
    for run_name in range(16):
        config_path = f"{RUNS_DIR}/run_{run_name}.json"
        failed_labels = analyze_failed_simulations(config_path)