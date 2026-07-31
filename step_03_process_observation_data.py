# python step_03_process_observation_data.py <filter_strategy> <NGC_1068_xray_flux_upper_limit_multiplier> <remove_4FGL_DR2_leftmost_point>

import os
import sys

import numpy as np

from src.simulate.get_simulate_am3 import get_am3
from src.utils.neutrino_sources import neutrino_sources
from src.utils.read_json import read_json
from src.process_observation_data import ConvertNeutrinoObservation, convert_photon_observation_multiple_catalog_name

def save_processed_observation_data(
    filter_strategy,
    source_name,
    catalog_name_list,
    redshift,
    xray_flux_upper_limit_multiplier=1.0,
    remove_4FGL_DR2_leftmost_point=False,
    config_path="./runs/run_0.json"
):
    am3_neutrino_grid_indices, neutrino_luminosity_integrand_low, neutrino_luminosity_integrand_up = ConvertNeutrinoObservation(
        source_name=source_name,
        redshift=redshift,
    ).interpolate_on_am3_egrid_neutrinos(result_am3.get_egrid_neutrinos())

    am3_photon_grid_indices, photon_luminosity_integrand_up = convert_photon_observation_multiple_catalog_name(
        source_name=source_name,
        catalog_name_list=catalog_name_list,
        redshift=redshift,
        xray_flux_upper_limit_multiplier=xray_flux_upper_limit_multiplier,
        remove_4FGL_DR2_leftmost_point=remove_4FGL_DR2_leftmost_point,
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
    NGC_1068_xray_flux_upper_limit_multiplier = float(sys.argv[2])
    remove_4FGL_DR2_leftmost_point = (sys.argv[3].lower() == "true")

    result_am3 = get_am3()
    
    save_processed_observation_data(
        filter_strategy=filter_strategy,
        source_name=neutrino_sources["NGC_1068"]["source_name"],
        catalog_name_list=neutrino_sources["NGC_1068"]["catalog_name_list"],
        redshift=neutrino_sources["NGC_1068"]["redshift"],
        xray_flux_upper_limit_multiplier=NGC_1068_xray_flux_upper_limit_multiplier,
        remove_4FGL_DR2_leftmost_point=remove_4FGL_DR2_leftmost_point
    )

    if filter_strategy == "default" or "schwarzschild_radius_0":
        for source_name in ["TXS_0506p056", "NGC_4151", "CGCG_420m015", "Circinus_Galaxy", "NGC_7469"]:
            neutrino_source = neutrino_sources[source_name]
            save_processed_observation_data(
                filter_strategy=filter_strategy,
                source_name=neutrino_source["source_name"],
                catalog_name_list=neutrino_source["catalog_name_list"],
                redshift=neutrino_source["redshift"],
            )