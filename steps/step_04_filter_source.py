# python ~/a2m3/steps/step_04_filter_source.py "~/a2m3/runs/run_name.json" <source_name> <filter_strategy>

import logging
import os
import sys
import warnings
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils.read_json import read_json
from src.luminosity_integrand_filter import neutrino_luminosity_integrand_filter, photon_luminosity_integrand_filter
from src.redshift_absorption import comoving_frame_density2comoving_frame_luminostiy_integrand

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger(__name__)

def filter_source_chunk(
    filter_result_source_name_path,
    dataset_label_path,
    dataset_density_path,
    processed_observation_data,
    batch_size=10000
):
    try:
        dataset_label = pd.read_parquet(dataset_label_path, columns=["simulation_id", "radius"])
        dataset_density = pd.read_parquet(dataset_density_path)

        merged_df = pd.merge(
            dataset_density, 
            dataset_label[["simulation_id", "radius"]], 
            on="simulation_id", 
            how="left"
        )

        spectrum_conversion = np.asarray(
            comoving_frame_density2comoving_frame_luminostiy_integrand(merged_df["radius"].to_numpy()),
            dtype=float
        )

        source_name_am3_neutrino_grid_indices = processed_observation_data["am3_neutrino_grid_indices"]
        source_name_neutrino_luminosity_integrand_low = processed_observation_data["neutrino_luminosity_integrand_low"]
        source_name_neutrino_luminosity_integrand_up = processed_observation_data["neutrino_luminosity_integrand_up"]
        source_name_am3_photon_grid_indices = processed_observation_data["am3_photon_grid_indices"]
        source_name_photon_luminosity_integrand_up = processed_observation_data["photon_luminosity_integrand_up"]

        simulation_ids = merged_df["simulation_id"].to_numpy()
        neutrino_density = merged_df["neutrino_density"].to_numpy()
        photon_density = merged_df["photon_density"].to_numpy()

        neutrino_filter_results = np.empty(len(merged_df), dtype=float)
        photon_filter_results = np.empty(len(merged_df), dtype=float)

        warning_counts = Counter()
        for start in range(0, len(merged_df), batch_size):
            stop = min(start + batch_size, len(merged_df))

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")

                # (batch, n_grid) luminosity integrands
                simulation_neutrino_luminosity_integrand = np.stack(neutrino_density[start:stop]).astype(float) * spectrum_conversion[start:stop, None]
                simulation_photon_luminosity_integrand = np.stack(photon_density[start:stop]).astype(float) * spectrum_conversion[start:stop, None]

                neutrino_filter_results[start:stop] = neutrino_luminosity_integrand_filter(
                    source_name_am3_neutrino_grid_indices,
                    source_name_neutrino_luminosity_integrand_low,
                    source_name_neutrino_luminosity_integrand_up,
                    simulation_neutrino_luminosity_integrand
                )
                photon_filter_results[start:stop] = photon_luminosity_integrand_filter(
                    source_name_am3_photon_grid_indices,
                    source_name_photon_luminosity_integrand_up,
                    simulation_photon_luminosity_integrand
                )

                for warning in w:
                    warning_counts[str(warning.message)] += 1

        # one summary line per distinct warning per file, instead of one line per batch
        for message, count in warning_counts.items():
            logger.warning(f"{count} batch(es) in {dataset_density_path} raised: {message}")

        pd.DataFrame({
            "simulation_id": simulation_ids,
            "neutrino_filter_result": neutrino_filter_results,
            "photon_filter_result": photon_filter_results
        }).to_parquet(filter_result_source_name_path, index=False)

    except Exception as e:
        logger.error(f"Error processing {dataset_density_path}: {e}")

# filter() is a built-in Python function
def filter_source(
    source_name,
    run_name,
    path,
    filter_strategy,
    number_of_chunks
):
    filter_result_source_name_dir = os.path.join(path, "runs", run_name, "filter_result", filter_strategy, f"by_{source_name}")
    os.makedirs(filter_result_source_name_dir, exist_ok=True)

    dataset_label_dir = os.path.join(path, "runs", run_name, "dataset_label")
    dataset_density_dir = os.path.join(path, "runs", run_name, "dataset_density")

    processed_observation_data_path = os.path.join(path, "processed_observation_data", filter_strategy, f"{source_name}.npz")
    with np.load(processed_observation_data_path) as data:
        processed_observation_data = {key: data[key] for key in data.files} 

    logger.info(f"Starting filtering run {run_name} source {source_name}")

    filter_result_paths = [os.path.join(filter_result_source_name_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    dataset_label_paths = [os.path.join(dataset_label_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    dataset_density_paths = [os.path.join(dataset_density_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]

    max_workers = min(os.cpu_count() or 1, 64)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [
            executor.submit(
                filter_source_chunk,
                filter_result_path,
                dataset_label_path,
                dataset_density_path,
                processed_observation_data
            )
            for filter_result_path, dataset_label_path, dataset_density_path
            in zip(filter_result_paths, dataset_label_paths, dataset_density_paths)
        ]
        for number_of_done, future in enumerate(as_completed(futures), start=1):
            future.result()
            if number_of_done % 100 == 0 or number_of_done == number_of_chunks:
                logger.info(f"Progress: {number_of_done}/{number_of_chunks} files done")

if __name__ == "__main__":
    config_path = os.path.abspath(os.path.expanduser(sys.argv[1]))
    source_name = sys.argv[2]
    filter_strategy = sys.argv[3]
    run_name, path, _, number_of_chunks, _, _, _ = read_json(config_path)

    log_file = os.path.join(path, "runs", run_name, "step_04_filter_source.log")
    if os.path.exists(log_file):
        os.remove(log_file)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)

    filter_source(source_name, run_name, path, filter_strategy, number_of_chunks)