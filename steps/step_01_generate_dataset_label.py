# python ~/a2m3/steps/step_01_generate_dataset_label.py "~/a2m3/runs/run_name.json"

import os
import sys
import gc
from concurrent.futures import ThreadPoolExecutor
from threading import Semaphore

import numpy as np
import pandas as pd

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.read_json import read_json
from src.hypercube_parameter_sets import hypercube_parameter_sets

def save_chunk(chunk, file_path, semaphore):
    try:
        chunk.to_parquet(file_path, index=False, engine="pyarrow")
        print(f"Saved: {file_path}")
    except Exception as e:
        print(f"An error occurred while saving {file_path}: {e}")
    finally:
        del chunk
        semaphore.release()

if __name__ == "__main__":
    config_path = os.path.abspath(os.path.expanduser(sys.argv[1]))
    run_name, path, number_of_simulations_per_chunk, number_of_chunks, seed, parameter_configs, _ = read_json(config_path)

    dataset_label_dir = os.path.join(path, "runs", run_name, "dataset_label")
    os.makedirs(dataset_label_dir, exist_ok=True)

    dataset_label = hypercube_parameter_sets(
        number_of_samples=number_of_simulations_per_chunk * number_of_chunks,
        seed=seed,
        configs=parameter_configs
    )

    max_workers = min(os.cpu_count() or 1, 16)
    semaphore = Semaphore(max_workers)
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for chunk_id in range(number_of_chunks):
            semaphore.acquire()

            start_idx = chunk_id * number_of_simulations_per_chunk
            end_idx = start_idx + number_of_simulations_per_chunk
            chunk_to_save = dataset_label.iloc[start_idx:end_idx].copy()
            file_path = os.path.join(dataset_label_dir, f"{chunk_id}.parquet")

            executor.submit(save_chunk, chunk_to_save, file_path, semaphore)

    del dataset_label
    gc.collect()

    parquet_count = len([f for f in os.listdir(dataset_label_dir) if f.endswith('.parquet') and os.path.isfile(os.path.join(dataset_label_dir, f))])
    print(f"{parquet_count}/{number_of_chunks} chunks generated successfully")