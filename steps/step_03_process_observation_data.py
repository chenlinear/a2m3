# python ~/a2m3/steps/step_03_process_observation_data.py <filter_strategy>

import os
import sys

import numpy as np

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulate.get_simulate_am3 import get_am3
from src.utils.neutrino_sources import neutrino_sources
from src.utils.read_json import read_json
from src.utils.paths import RUNS_DIR
from src.process_observation_data import convert_neutrino_observation, convert_photon_observation_multiple_catalog_name

def save_processed_observation_data(
    result_am3,
    filter_strategy,
    source_name,
    config_path=f"{RUNS_DIR}/run_0.json"
):
    neutrino_source = neutrino_sources[source_name]

    am3_neutrino_grid_indices, neutrino_luminosity_integrand_low, neutrino_luminosity_integrand_up = convert_neutrino_observation(
        source_name=source_name,
        redshift=neutrino_source["redshift"],
        am3_egrid_neutrinos=result_am3.get_egrid_neutrinos()
    )

    am3_photon_grid_indices, photon_luminosity_integrand_up = convert_photon_observation_multiple_catalog_name(
        source_name=source_name,
        catalog_name_list=neutrino_source["catalog_name_list"],
        redshift=neutrino_source["redshift"],
        column_density=neutrino_source["column_density"],
        am3_egrid_photons=result_am3.get_egrid_photons()
    )

    _, path, _, _, _, _, _ = read_json(config_path)
    processed_observation_data_dir = os.path.join(path, "processed_observation_data", filter_strategy)
    os.makedirs(processed_observation_data_dir, exist_ok=True)
    processed_observation_data_path = os.path.join(processed_observation_data_dir, f"{source_name}.npz")

    np.savez(
        processed_observation_data_path,
        am3_neutrino_grid_indices = am3_neutrino_grid_indices,
        neutrino_luminosity_integrand_low = neutrino_luminosity_integrand_low,
        neutrino_luminosity_integrand_up = neutrino_luminosity_integrand_up,
        am3_photon_grid_indices = am3_photon_grid_indices,
        photon_luminosity_integrand_up = photon_luminosity_integrand_up
    )

if __name__ == "__main__":
    filter_strategy = sys.argv[1]

    result_am3 = get_am3()

    if filter_strategy == "default":
        source_names = list(neutrino_sources)
    else:
        source_names = ["NGC_1068"]

    for source_name in source_names:
        save_processed_observation_data(
            result_am3=result_am3,
            filter_strategy=filter_strategy,
            source_name=source_name
        )