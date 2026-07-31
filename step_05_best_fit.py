import os
from concurrent.futures import ProcessPoolExecutor
from functools import partial

import numpy as np
import pandas as pd

from src.simulate.get_simulate_am3 import get_am3, simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon
from src.average import average
from src.utils.neutrino_sources import neutrino_sources
from src.utils.read_json import read_json
from src.calculate_luminosity import calculate_luminosity
from src.plot import plot_observer_frame_flux
from src.redshift_ebl import radius2corona_radius, corona_radius2radius

def best_fit_in_chunk(
    dataset_label_path,
    filter_result_source_name_path,
    top_n_in_chunk,
    average_type,
    weight_on_neutrino_filter_result=None,
    power_exponent=None,
    neutrino_filter_result_upper_limit=None,
    photon_filter_result_upper_limit=None,
    average_filter_result_upper_limit=None,
    radius_lower_limit=None
):
    dataset_label = pd.read_parquet(dataset_label_path)
    filter_result_source_name = pd.read_parquet(filter_result_source_name_path)

    filter_result_source_name = dataset_label.merge(
        filter_result_source_name, 
        on="simulation_id", 
        how="left"
    )

    if neutrino_filter_result_upper_limit is not None:
        filter_result_source_name = filter_result_source_name[
            filter_result_source_name["neutrino_filter_result"] <= neutrino_filter_result_upper_limit
        ]
    if photon_filter_result_upper_limit is not None:
        filter_result_source_name = filter_result_source_name[
            filter_result_source_name["photon_filter_result"] <= photon_filter_result_upper_limit
        ]
    if radius_lower_limit is not None:
        filter_result_source_name = filter_result_source_name[
            filter_result_source_name["radius"] >= radius_lower_limit
        ]

    filter_result_source_name["average_filter_result"] = average(
        filter_result_source_name["neutrino_filter_result"],
        filter_result_source_name["photon_filter_result"],
        average_type,
        weight_on_neutrino_filter_result,
        power_exponent
    )
    if average_filter_result_upper_limit is not None:
        filter_result_source_name = filter_result_source_name[
            filter_result_source_name["average_filter_result"] <= average_filter_result_upper_limit
        ]

    filter_result_source_name = filter_result_source_name.sort_values(
        by=["average_filter_result"], 
        ascending=[True]
    ).reset_index(drop=True)

    return filter_result_source_name.head(top_n_in_chunk)

def show_best_fit(
    config_path,
    filter_strategy,
    source_name,
    schwarzschild_radius,
    top_n=10,
    top_n_in_chunk=5,
    average_type="arithmetic",
    weight_on_neutrino_filter_result=None,
    power_exponent=None,
    neutrino_filter_result_upper_limit=None,
    photon_filter_result_upper_limit=None,
    average_filter_result_upper_limit=None,
    relative_radius_lower_limit=None,
    relative_corona_radius_lower_limit=None,
    print_and_show=True
):
    # set radius_lower_limit
    if relative_corona_radius_lower_limit is not None:
        if relative_radius_lower_limit is not None:
            raise ValueError("Cannot specify both radius_lower_limit and corona_radius_lower_limit.")
        else:
            # we might pass schwarzschild_radius = None, so we don't use schwarzschild_radius here
            corona_radius_lower_limit = relative_corona_radius_lower_limit * neutrino_sources[source_name]["schwarzschild_radius"]
            radius_lower_limit = corona_radius2radius(corona_radius_lower_limit, schwarzschild_radius)
    else:
        if relative_radius_lower_limit is not None:
            # we might pass schwarzschild_radius = None, so we don't use schwarzschild_radius here
            radius_lower_limit = relative_radius_lower_limit * neutrino_sources[source_name]["schwarzschild_radius"]
        else:
            radius_lower_limit = None

    run_name, path, _, number_of_chunks, _, _, _ = read_json(config_path)

    dataset_label_dir = os.path.join(path, "runs", run_name, "dataset_label")
    filter_result_source_name_dir = os.path.join(path, "runs", run_name, "filter_result", filter_strategy, f"by_{source_name}")

    dataset_label_paths = [os.path.join(dataset_label_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    filter_result_paths = [os.path.join(filter_result_source_name_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]

    worker_func = partial(
        best_fit_in_chunk,
        top_n_in_chunk=top_n_in_chunk,
        average_type=average_type,
        weight_on_neutrino_filter_result=weight_on_neutrino_filter_result,
        power_exponent=power_exponent,
        neutrino_filter_result_upper_limit=neutrino_filter_result_upper_limit,
        photon_filter_result_upper_limit=photon_filter_result_upper_limit,
        average_filter_result_upper_limit=average_filter_result_upper_limit,
        radius_lower_limit=radius_lower_limit
    )

    max_workers = min(os.cpu_count() or 1, 32)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        all_top_results = list(executor.map(worker_func, dataset_label_paths, filter_result_paths))

    combined_results = pd.concat(all_top_results, ignore_index=True)
    del all_top_results

    combined_results = combined_results.sort_values(
        by=["average_filter_result"], 
        ascending=[True]
    ).reset_index(drop=True)

    combined_results = combined_results.head(top_n)
    combined_results["corona_radius"] = radius2corona_radius(combined_results["radius"], schwarzschild_radius)

    def move_col(df, col_to_move, target_col):
        idx = df.columns.get_loc(target_col)
        df.insert(idx, col_to_move, df.pop(col_to_move))
        return df
    combined_results = move_col(combined_results, "corona_radius", "pp_target_proton_density")

    # local minimum, so we remove it
    if ("run_15" in config_path) and (filter_strategy == "schwarzschild_radius_0") and (source_name == "CGCG_420m015") and (schwarzschild_radius == None):
        combined_results = combined_results[combined_results["simulation_id"] != 6889706].reset_index(drop=True)

    if print_and_show:
        with pd.option_context("display.max_columns", None, "display.width", 140):
            print(combined_results)

    return combined_results

am3 = get_am3()

def plot_and_calculate_luminosities(
    config_path,
    simulation_id,
    source_name,
    schwarzschild_radius,
    redshift,
    neutrino_min_energy=None,
    neutrino_max_energy=None,
    xray_min_energies=[0.3e3, 15e3],
    xray_max_energies=[10e3,  55e3],
    print_and_show=True,
    simplified_plot=False,
    neutrino_flux_only=False,
    neutrino_flux_only_color=None,
    neutrino_flux_only_alpha=None,
    neutrino_flux_only_label=None,
    neutrino_flux_only_zorder=None
):
    def get_dataset_label(config_path, simulation_id):
        run_name, path, number_of_simulations_per_chunk, _, _, _, proton_cutoff = read_json(config_path)
    
        chunk_id, idx_in_chunk = divmod(simulation_id, number_of_simulations_per_chunk)
    
        dataset_label_chunk_id_path = os.path.join(path, "runs", run_name, "dataset_label", f"{chunk_id}.parquet")
        dataset_label_chunk_id = pd.read_parquet(dataset_label_chunk_id_path)
        dataset_label_simulation_id = dataset_label_chunk_id.iloc[idx_in_chunk]
        return dataset_label_simulation_id, proton_cutoff

    dataset_label_simulation_id, proton_cutoff = get_dataset_label(config_path, simulation_id)

    result_am3 = simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon(
        am3=am3,
        mag_field=dataset_label_simulation_id["mag_field"],
        radius=dataset_label_simulation_id["radius"],
        pp_target_proton_density=dataset_label_simulation_id["pp_target_proton_density"],
        proton_injection_luminosity=dataset_label_simulation_id["proton_injection_luminosity"],
        proton_cutoff=proton_cutoff,
        proton_min_energy=dataset_label_simulation_id["proton_min_energy"],
        proton_max_energy_min_energy_ratio=dataset_label_simulation_id["proton_max_energy_min_energy_ratio"],
        proton_spectral_index=dataset_label_simulation_id["proton_spectral_index"],
        electron_injection_luminosity=dataset_label_simulation_id["electron_injection_luminosity"],
        electron_temperature=dataset_label_simulation_id["electron_temperature"],
        photon_injection_luminosity=dataset_label_simulation_id["photon_injection_luminosity"],
        photon_temperature=dataset_label_simulation_id["photon_temperature"]
    )

    if print_and_show:
        x_energy, y_flux = plot_observer_frame_flux(
            result_am3=result_am3,
            source_name=source_name,
            redshift=redshift,
            schwarzschild_radius=schwarzschild_radius,
            neutrino_flux_only=neutrino_flux_only,
            neutrino_flux_only_color=neutrino_flux_only_color,
            neutrino_flux_only_alpha=neutrino_flux_only_alpha,
            neutrino_flux_only_label=neutrino_flux_only_label,
            neutrino_flux_only_zorder=neutrino_flux_only_zorder,
            simplified_plot=simplified_plot,
            config_path=config_path
        )
        if neutrino_flux_only:
            return x_energy, y_flux

    if not neutrino_flux_only:
        neutrino_luminosity = calculate_luminosity(
            particle_type="neutrino",
            result_am3=result_am3,
            schwarzschild_radius=schwarzschild_radius,
            redshift=redshift,
            apply_ebl=False,
            min_energy=neutrino_min_energy,
            max_energy=neutrino_max_energy,
            print_and_show=print_and_show
        )

        if len(xray_min_energies) != len(xray_max_energies):
            raise ValueError("xray_min_energies and xray_max_energies lists must have the same number of elements.")

        xray_luminosities = [
            calculate_luminosity(
                particle_type="photon",
                result_am3=result_am3,
                schwarzschild_radius=schwarzschild_radius,
                redshift=redshift,
                apply_ebl=True,
                min_energy=xray_min_energy,
                max_energy=xray_max_energy,
                print_and_show=print_and_show
            )
            for xray_min_energy, xray_max_energy in zip(xray_min_energies, xray_max_energies)
        ]

        return (neutrino_luminosity, *xray_luminosities)