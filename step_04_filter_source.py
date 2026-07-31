# python step_04_filter_source.py "./runs/run_name.json" <source_name> <schwarzschild_radius> <filter_strategy>

import logging
import os
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from itertools import repeat

import numpy as np
import pandas as pd

from src.utils.read_json import read_json
from src.luminosity_integrand_filter import neutrino_luminosity_integrand_filter, photon_luminosity_integrand_filter
from src.redshift_ebl import comoving_frame_density2comoving_frame_luminostiy_integrand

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
    schwarzschild_radius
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

        spectrum_conversion = comoving_frame_density2comoving_frame_luminostiy_integrand(merged_df["radius"], schwarzschild_radius)
        merged_df["neutrino_luminosity_integrand"] = merged_df["neutrino_density"] * spectrum_conversion
        merged_df["photon_luminosity_integrand"] = merged_df["photon_density"] * spectrum_conversion

        source_name_am3_neutrino_grid_indices = processed_observation_data["am3_neutrino_grid_indices"]
        source_name_neutrino_luminosity_integrand_low = processed_observation_data["neutrino_luminosity_integrand_low"]
        source_name_neutrino_luminosity_integrand_up = processed_observation_data["neutrino_luminosity_integrand_up"]
        source_name_am3_photon_grid_indices = processed_observation_data["am3_photon_grid_indices"]
        source_name_photon_luminosity_integrand_up = processed_observation_data["photon_luminosity_integrand_up"]

        results = []
        for row in merged_df.itertuples(index=False):
            simulation_id = row.simulation_id
            simulation_neutrino_luminosity_integrand = np.array(row.neutrino_luminosity_integrand)
            simulation_photon_luminosity_integrand = np.array(row.photon_luminosity_integrand)

            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                neutrino_filter_result = neutrino_luminosity_integrand_filter(
                    source_name_am3_neutrino_grid_indices,
                    source_name_neutrino_luminosity_integrand_low,
                    source_name_neutrino_luminosity_integrand_up,
                    simulation_neutrino_luminosity_integrand
                )
                photon_filter_result = photon_luminosity_integrand_filter(
                    source_name_am3_photon_grid_indices,
                    source_name_photon_luminosity_integrand_up,
                    simulation_photon_luminosity_integrand
                )

                results.append({
                    "simulation_id": simulation_id,
                    "neutrino_filter_result": neutrino_filter_result,
                    "photon_filter_result": photon_filter_result
                })

                if len(w) > 0:
                    for warning in w:
                        logger.warning(f"Warning detected at simulation {simulation_id}: {warning.message}")

        pd.DataFrame(results).to_parquet(filter_result_source_name_path, index=False)
        logger.info(f"Done: {filter_result_source_name_path}")

    except Exception as e:
        logger.error(f"Error processing {dataset_density_path}: {e}")

# filter() is a built-in Python function
def filter_source(
    source_name,
    run_name,
    path,
    filter_strategy,
    number_of_chunks,
    schwarzschild_radius
):
    filter_result_source_name_dir = os.path.join(path, "runs", run_name, "filter_result", filter_strategy, f"by_{source_name}")
    os.makedirs(filter_result_source_name_dir, exist_ok=True)

    dataset_label_dir = os.path.join(path, "runs", run_name, "dataset_label")
    dataset_density_dir = os.path.join(path, "runs", run_name, "dataset_density")

    processed_observation_data_path = os.path.join(path, "processed_observation_data", filter_strategy, f"{source_name}.npz")
    with np.load(processed_observation_data_path) as data:
        processed_observation_data = {key: data[key] for key in data.files} 

    logger.info(f"Starting filtering for source: {source_name}")

    filter_result_paths = [os.path.join(filter_result_source_name_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    dataset_label_paths = [os.path.join(dataset_label_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    dataset_density_paths = [os.path.join(dataset_density_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]

    max_workers = min(os.cpu_count() or 1, 64)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        list(executor.map(
            filter_source_chunk,
            filter_result_paths,
            dataset_label_paths,
            dataset_density_paths,
            repeat(processed_observation_data),
            repeat(schwarzschild_radius)
        ))

if __name__ == "__main__":
    config_path = sys.argv[1]
    source_name = sys.argv[2]
    schwarzschild_radius = float(sys.argv[3])
    filter_strategy = sys.argv[4]
    run_name, path, _, number_of_chunks, _, _, _ = read_json(config_path)

    log_file = os.path.join(path, "runs", run_name, "step_04_filter_source.log")
    if os.path.exists(log_file):
        os.remove(log_file)
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logger.addHandler(file_handler)

    filter_source(source_name, run_name, path, filter_strategy, number_of_chunks, schwarzschild_radius)