# python ~/a2m3/steps/step_05_plots.py

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u
from scipy.optimize import minimize
from scipy.special import exp10

# a2m3, the folder above steps/, goes first on sys.path so that src can be imported
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.simulate.get_simulate_am3 import get_am3, simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon
from src.utils.neutrino_sources import neutrino_sources
from src.utils.read_json import read_json
from src.utils.paths import RUNS_DIR, PLOTS_DIR, RESULTS_DIR
from src.average import average
from src.calculate_luminosity import calculate_luminosity
from src.plot import format_name, plot_observer_frame_flux, plot_diffuse_neutrino_flux, plot_cosmic_ray, DIFFUSE_FLUX_COLOR_DIR, DIFFUSE_FLUX_PATHS
from src.redshift_absorption import comoving_frame_luminosity_integrand2observer_frame_flux, radius2corona_radius, corona_radius2radius

r"""Best fits"""

def is_first_neutrino_flux_peak_the_highest(neutrino_density, am3_egrid_neutrinos):
    if len(neutrino_density) == 0:
        return np.zeros(0, dtype=bool)

    neutrino_flux = np.stack(neutrino_density).astype(float) * am3_egrid_neutrinos
    is_decreasing = np.diff(neutrino_flux, axis=1) < 0
    first_peak_index = np.where(is_decreasing.any(axis=1), is_decreasing.argmax(axis=1), neutrino_flux.shape[1] - 1)
    first_peak = neutrino_flux[np.arange(len(neutrino_flux)), first_peak_index]
    return neutrino_flux.max(axis=1) <= first_peak

def is_neutrino_flux_only_increasing_in_observed_energy_range(neutrino_density, am3_egrid_neutrinos, am3_neutrino_grid_indices):
    if len(neutrino_density) == 0:
        return np.zeros(0, dtype=bool)

    neutrino_flux = np.stack(neutrino_density)[:, am3_neutrino_grid_indices].astype(float) * am3_egrid_neutrinos[am3_neutrino_grid_indices]
    return (np.diff(neutrino_flux, axis=1) >= 0).all(axis=1)

def best_fit_in_chunk(
    dataset_label_path,
    filter_result_source_name_path,
    dataset_density_path,
    top_n_in_chunk,
    am3_egrid_neutrinos,
    am3_neutrino_grid_indices,
    average_type="arithmetic",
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

    if not filter_result_source_name.empty:
        dataset_density = pd.read_parquet(dataset_density_path, columns=["simulation_id", "neutrino_density"])
        dataset_density = dataset_density[dataset_density["simulation_id"].isin(filter_result_source_name["simulation_id"])]
        neutrino_density = dataset_density["neutrino_density"].to_numpy()
        is_first_peak_highest = is_first_neutrino_flux_peak_the_highest(
            neutrino_density,
            am3_egrid_neutrinos
        )
        is_only_increasing = is_neutrino_flux_only_increasing_in_observed_energy_range(
            neutrino_density,
            am3_egrid_neutrinos,
            am3_neutrino_grid_indices
        )
        filter_result_source_name = filter_result_source_name[
            filter_result_source_name["simulation_id"].isin(dataset_density.loc[is_first_peak_highest & ~is_only_increasing, "simulation_id"])
        ]

    filter_result_source_name = filter_result_source_name.sort_values(
        by=["average_filter_result"],
        ascending=[True]
    ).reset_index(drop=True)

    return filter_result_source_name.head(top_n_in_chunk)

def get_best_fits_csv_path(
    run_name,
    filter_strategy,
    source_name,
    top_n=10,
    average_type="arithmetic",
    weight_on_neutrino_filter_result=None,
    power_exponent=None,
    neutrino_filter_result_upper_limit=None,
    photon_filter_result_upper_limit=None,
    average_filter_result_upper_limit=None,
    relative_radius_lower_limit=None,
    relative_corona_radius_lower_limit=None
):
    settings = {
        "top": top_n,
        "average": average_type,
        "weight": weight_on_neutrino_filter_result,
        "power": power_exponent,
        "neutrino_ul": neutrino_filter_result_upper_limit,
        "photon_ul": photon_filter_result_upper_limit,
        "average_ul": average_filter_result_upper_limit,
        "relative_radius_ll": relative_radius_lower_limit,
        "relative_corona_radius_ll": relative_corona_radius_lower_limit
    }
    settings_name = "_".join(
        f"{key}_{value:g}" if isinstance(value, (int, float)) else f"{key}_{value}"
        for key, value in settings.items() if value is not None
    )
    return f"{RESULTS_DIR}/best_fits_{run_name}_{filter_strategy}_by_{source_name}_{settings_name}.csv"

def show_best_fit(
    config_path,
    filter_strategy,
    source_name,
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
    print_and_show=True,
    save_csv=True
):
    schwarzschild_radius = neutrino_sources[source_name]["schwarzschild_radius"]

    # set radius_lower_limit
    if relative_corona_radius_lower_limit is not None:
        if relative_radius_lower_limit is not None:
            raise ValueError("Cannot specify both radius_lower_limit and corona_radius_lower_limit.")
        else:
            corona_radius_lower_limit = relative_corona_radius_lower_limit * schwarzschild_radius
            radius_lower_limit = corona_radius2radius(corona_radius_lower_limit, schwarzschild_radius)
    else:
        if relative_radius_lower_limit is not None:
            radius_lower_limit = relative_radius_lower_limit * schwarzschild_radius
        else:
            radius_lower_limit = None

    run_name, path, _, number_of_chunks, _, _, _ = read_json(config_path)

    dataset_label_dir = os.path.join(path, "runs", run_name, "dataset_label")
    filter_result_source_name_dir = os.path.join(path, "runs", run_name, "filter_result", filter_strategy, f"by_{source_name}")
    dataset_density_dir = os.path.join(path, "runs", run_name, "dataset_density")

    dataset_label_paths = [os.path.join(dataset_label_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    filter_result_paths = [os.path.join(filter_result_source_name_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]
    dataset_density_paths = [os.path.join(dataset_density_dir, f"{chunk_id}.parquet") for chunk_id in range(number_of_chunks)]

    processed_observation_data_path = os.path.join(path, "processed_observation_data", filter_strategy, f"{source_name}.npz")
    with np.load(processed_observation_data_path) as data:
        am3_neutrino_grid_indices = data["am3_neutrino_grid_indices"]

    worker_func = partial(
        best_fit_in_chunk,
        top_n_in_chunk=top_n_in_chunk,
        am3_egrid_neutrinos=get_cached_am3().get_egrid_neutrinos(),
        am3_neutrino_grid_indices=am3_neutrino_grid_indices,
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
        all_top_results = list(executor.map(worker_func, dataset_label_paths, filter_result_paths, dataset_density_paths))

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

    if save_csv:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        combined_results.to_csv(
            get_best_fits_csv_path(
                run_name=run_name,
                filter_strategy=filter_strategy,
                source_name=source_name,
                top_n=top_n,
                average_type=average_type,
                weight_on_neutrino_filter_result=weight_on_neutrino_filter_result,
                power_exponent=power_exponent,
                neutrino_filter_result_upper_limit=neutrino_filter_result_upper_limit,
                photon_filter_result_upper_limit=photon_filter_result_upper_limit,
                average_filter_result_upper_limit=average_filter_result_upper_limit,
                relative_radius_lower_limit=relative_radius_lower_limit,
                relative_corona_radius_lower_limit=relative_corona_radius_lower_limit
            ),
            index=False
        )

    if print_and_show:
        with pd.option_context("display.max_columns", None, "display.width", 140):
            print(combined_results)

    return combined_results

SOURCE_NAMES = list(neutrino_sources)

r"""Simulation of a best fit"""

@lru_cache(maxsize=None)
def get_cached_am3():
    return get_am3()

def simulate_best_fit(am3, config_path, simulation_id, **simulate_am3_kwargs):
    run_name, path, number_of_simulations_per_chunk, _, _, _, proton_cutoff = read_json(config_path)
    chunk_id, idx_in_chunk = divmod(simulation_id, number_of_simulations_per_chunk)
    dataset_label_chunk_id_path = os.path.join(path, "runs", run_name, "dataset_label", f"{chunk_id}.parquet")
    dataset_label_simulation_id = pd.read_parquet(dataset_label_chunk_id_path).iloc[idx_in_chunk]

    return simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon(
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
        photon_temperature=dataset_label_simulation_id["photon_temperature"],
        **simulate_am3_kwargs
    )

def plot_and_calculate_luminosities(
    config_path,
    simulation_id,
    source_name,
    neutrino_min_energy=None,
    neutrino_max_energy=None,
    xray_min_energies=(0.3e3, 15e3),
    xray_max_energies=(10e3,  55e3),
    xray_after_absorption=False,
    print_and_show=True,
    simplified_plot=False,
    diffuse_flux=False,
    flux_color=None,
    flux_alpha=None,
    flux_label=None,
    flux_zorder=None,
    plot_proton_flux=True,
    simulation_id_in_plot_name=False
):
    """
    The plotted photon fluxes are observed fluxes, after EBL absorption and Klein-Nishina absorption by the column density.
    The X-ray luminosities are before the absorptions, unless xray_after_absorption is True.
    plot_proton_flux is only used when diffuse_flux is True.
    simulation_id_in_plot_name puts simulation_id in the name of the saved plot, so that it doesn't overwrite the plot of the best fit.
    """
    neutrino_source = neutrino_sources[source_name]

    result_am3 = simulate_best_fit(am3=get_cached_am3(), config_path=config_path, simulation_id=simulation_id)

    if print_and_show:
        fluxes = plot_observer_frame_flux(
            result_am3=result_am3,
            source_name=source_name,
            redshift=neutrino_source["redshift"],
            column_density=neutrino_source["column_density"],
            diffuse_flux=diffuse_flux,
            flux_color=flux_color,
            flux_alpha=flux_alpha,
            flux_label=flux_label,
            flux_zorder=flux_zorder,
            plot_proton_flux=plot_proton_flux,
            simplified_plot=simplified_plot,
            config_path=config_path,
            simulation_id=simulation_id if simulation_id_in_plot_name else None
        )
        # neutrino_energy_grid, neutrino_flux, photon_energy_grid, photon_flux, proton_energy_grid, proton_flux
        if diffuse_flux:
            return fluxes

    if diffuse_flux:
        return None

    if len(xray_min_energies) != len(xray_max_energies):
        raise ValueError("xray_min_energies and xray_max_energies lists must have the same number of elements.")

    neutrino_luminosity = calculate_luminosity(
        particle_type="neutrino",
        result_am3=result_am3,
        redshift=neutrino_source["redshift"],
        min_energy=neutrino_min_energy,
        max_energy=neutrino_max_energy,
        print_and_show=print_and_show
    )
    xray_luminosities = [
        calculate_luminosity(
            particle_type="photon",
            result_am3=result_am3,
            redshift=neutrino_source["redshift"],
            column_density=neutrino_source["column_density"],
            apply_absorption=xray_after_absorption,
            min_energy=xray_min_energy,
            max_energy=xray_max_energy,
            print_and_show=print_and_show
        )
        for xray_min_energy, xray_max_energy in zip(xray_min_energies, xray_max_energies)
    ]

    return (neutrino_luminosity, *xray_luminosities)

def show_and_plot_best_fit(
    config_path,
    filter_strategy,
    source_name,
    top_n=10,
    average_filter_result_upper_limit=None,
    relative_radius_lower_limit=None,
    simplified_plot=True,
    plot_fluxes=True
):
    combined_labels = show_best_fit(
        config_path=config_path,
        filter_strategy=filter_strategy,
        source_name=source_name,
        top_n=top_n,
        average_filter_result_upper_limit=average_filter_result_upper_limit,
        relative_radius_lower_limit=relative_radius_lower_limit
    )
    if plot_fluxes and not combined_labels.empty:
        simulation_id = combined_labels.loc[combined_labels["neutrino_filter_result"].idxmin(), "simulation_id"]
        print(f"Plotting simulation_id {simulation_id} with the lowest neutrino_filter_result")
        plot_and_calculate_luminosities(
            config_path=config_path,
            simulation_id=simulation_id,
            source_name=source_name,
            simplified_plot=simplified_plot
        )
    return combined_labels

r"""Best fit tables"""

PARAMETER_LATEX_LABELS = {
    "mag_field": r"$B$ [G]",
    "radius": r"$R$ [cm]",
    "pp_target_proton_density": r"$n_p$ [$\mathrm{cm}^{-3}$]",
    "proton_injection_luminosity": r"$L_p$ [erg/s]",
    "proton_min_energy": r"$E_{p, \mathrm{min}}$ [eV]",
    "proton_max_energy_min_energy_ratio": r"$E_{p, \mathrm{max}} / E_{p, \mathrm{min}}$",
    "proton_spectral_index": r"$\alpha_p$",
    "electron_injection_luminosity": r"$L_e$ [erg/s]",
    "electron_temperature": r"$T_e$ [eV]",
    "photon_injection_luminosity": r"$L_\gamma$ [erg/s]",
    "photon_temperature": r"$T_\gamma$ [eV]"
}

# columns of write_best_fit_tables, in this order, if they are free parameters of the run
BEST_FIT_TABLE_PARAMETERS = [
    "mag_field",
    "radius",
    "proton_injection_luminosity",
    "proton_min_energy",
    "proton_max_energy_min_energy_ratio",
    "proton_spectral_index",
    "electron_injection_luminosity",
    "electron_temperature",
    "photon_injection_luminosity",
    "photon_temperature",
    "pp_target_proton_density"
]
NUMBER_WORDS = {2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten"}

def format_latex_scientific(value):
    r"""1211.1 -> $1.2 \times 10^{3}$"""
    mantissa, exponent = f"{value:.1e}".split("e")
    return rf"${mantissa} \times 10^{{{int(exponent)}}}$"

def format_latex_number(value):
    r"""For captions: 2.0 -> 2, 0.6 -> 0.6, 0.001 -> 10^{-3}, 0.0005 -> 5 \times 10^{-4}"""
    if value == 0 or 1e-2 <= abs(value) < 1e3:
        return f"{value:g}"
    mantissa, exponent = f"{value:e}".split("e")
    mantissa = f"{float(mantissa):g}"
    power = f"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa} \times {power}"

def format_latex_energy(energy):
    """Energy in eV -> (number, unit), e.g. 500000.0 -> ("500", "keV")"""
    for unit, scale in [("GeV", 1e9), ("MeV", 1e6), ("keV", 1e3)]:
        if energy >= scale:
            return f"{energy / scale:g}", unit
    return f"{energy:g}", "eV"

def join_words(words):
    """[a] -> a, [a, b] -> a and b, [a, b, c] -> a, b and c"""
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]

def get_parameter_symbol(parameter):
    """Symbol in PARAMETER_LATEX_LABELS without the unit and the dollar signs, e.g. T_e for electron_temperature"""
    return PARAMETER_LATEX_LABELS[parameter].split(" [")[0].strip("$")

def get_delta_criteria(upper_limits):
    r"""
    {source_name: upper limit of Delta} -> caption text with the sources grouped by upper limit, e.g.
    $\Delta \le 10^{-3}$ for NGC 1068 and NGC 7469, and $\Delta \le 0.6$ for TXS 0506+056
    """
    names_by_upper_limit = {}
    for source_name, upper_limit in upper_limits.items():
        name = format_name(source_name)
        names_by_upper_limit.setdefault(upper_limit, []).append(f"the {name}" if name.endswith("Galaxy") else name)

    criteria = [rf"$\Delta \le {format_latex_number(upper_limit)}$" for upper_limit in names_by_upper_limit]
    if len(criteria) == 1:
        return criteria[0]
    criteria = [f"{criterion} for {join_words(names)}" for criterion, names in zip(criteria, names_by_upper_limit.values())]
    return ", ".join(criteria[:-1]) + ", and " + criteria[-1]

def write_best_fit_tables(
    runs,
    filter_strategy,
    average_filter_result_upper_limit,
    relative_radius_lower_limit,
    top_n=10,
    section_label="44"
):
    tables = []
    run_names = []
    first_table = None
    for config_path, run in runs.items():
        run_name, _, _, _, _, parameter_configs, _ = read_json(config_path)
        run_names.append(run_name)
        fixed_values = {config["name"]: config["low"] for config in parameter_configs if config["distribution"] is None}
        parameters = [parameter for parameter in BEST_FIT_TABLE_PARAMETERS if parameter not in fixed_values]
        upper_limits = {
            source_name: run.get("best_fit_overrides", {}).get(source_name, average_filter_result_upper_limit)
            for source_name in SOURCE_NAMES
        }

        # caption
        selection = (
            rf"For each source, we list the fits that satisfy $R \ge {format_latex_number(relative_radius_lower_limit)} R_S$ "
            rf"and {get_delta_criteria(upper_limits)}; see Section~\ref{{{section_label}}}."
        )
        temperatures = []
        for parameter in ["electron_temperature", "photon_temperature"]:
            if parameter in fixed_values:
                number, unit = format_latex_energy(fixed_values[parameter])
                temperatures.append(rf"${get_parameter_symbol(parameter)} = {number}$\,{unit}")
        if temperatures:
            selection += f" The temperature{'s are' if len(temperatures) > 1 else ' is'} fixed to {join_words(temperatures)}."

        paper_run = f"run {run['paper_name']} ({run['paper_description']})"
        label = f"tab:best_fits_run_{run['paper_name']}"
        if first_table is not None and selection == first_table["selection"]:
            caption = rf"Same as Table~\ref{{{first_table['label']}}}, for {paper_run}"
            new_parameters = [parameter for parameter in parameters if parameter not in first_table["parameters"]]
            if new_parameters:
                symbols = join_words([f"${get_parameter_symbol(parameter)}$" for parameter in new_parameters])
                caption += f", where {symbols} {'is a free parameter' if len(new_parameters) == 1 else 'are free parameters'}"
            caption += "."
        else:
            number_of_sources = NUMBER_WORDS.get(len(SOURCE_NAMES), len(SOURCE_NAMES))
            caption = f"Best fit parameters for the {number_of_sources} sources from {paper_run}. {selection}"
        if first_table is None:
            first_table = {"label": label, "parameters": parameters, "selection": selection}

        # table
        lines = [
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{{caption}}}",
            rf"\label{{{label}}}",
            r"\footnotesize",
            r"\setlength{\tabcolsep}{3pt}",
            rf"\begin{{tabular}}{{l{'c' * (len(parameters) + 1)}}}",
            r"\toprule",
            " & ".join(["Source"] + [PARAMETER_LATEX_LABELS[parameter] for parameter in parameters] + [r"$\Delta$"]) + r" \\"
        ]
        for source_name in SOURCE_NAMES:
            csv_path = get_best_fits_csv_path(
                run_name=run_name,
                filter_strategy=filter_strategy,
                source_name=source_name,
                top_n=top_n,
                average_filter_result_upper_limit=upper_limits[source_name],
                relative_radius_lower_limit=relative_radius_lower_limit
            )
            best_fits = pd.read_csv(csv_path).to_dict("records")

            lines.append(r"\midrule")
            if not best_fits:
                lines.append(rf"{format_name(source_name)} & \multicolumn{{{len(parameters) + 1}}}{{c}}{{no fit}} \\")
            for i, best_fit in enumerate(best_fits):
                cells = [format_name(source_name) if i == 0 else ""]
                cells += [
                    f"${best_fit[parameter]:.1f}$" if parameter == "proton_spectral_index" else format_latex_scientific(best_fit[parameter])
                    for parameter in parameters
                ]
                delta = best_fit["average_filter_result"]
                cells.append("$0$" if delta == 0 else format_latex_scientific(delta))
                lines.append(" & ".join(cells) + r" \\")
        lines += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
        tables.append("\n".join(lines))

    output_path = f"{RESULTS_DIR}/best_fit_tables_{'_'.join(run_names)}_{filter_strategy}.txt"
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        f.write("\n\n".join(tables) + "\n")
    print(f"Saved the best fit tables to {output_path}")

r"""Plots of all sources"""

def get_best_fits_of_all_sources(
    config_path,
    filter_strategy,
    average_filter_result_upper_limit,
    relative_radius_lower_limit,
    average_filter_result_upper_limit_overrides=None,
    top_n=1000,
    top_n_in_chunk=10
):
    average_filter_result_upper_limit_overrides = average_filter_result_upper_limit_overrides or {}

    return {
        source_name: show_best_fit(
            config_path=config_path,
            filter_strategy=filter_strategy,
            source_name=source_name,
            top_n=top_n,
            top_n_in_chunk=top_n_in_chunk,
            average_filter_result_upper_limit=average_filter_result_upper_limit_overrides.get(source_name, average_filter_result_upper_limit),
            relative_radius_lower_limit=relative_radius_lower_limit,
            print_and_show=False,
            save_csv=False
        )
        for source_name in SOURCE_NAMES
    }

MIN_ALPHA = 0.25
MAX_ALPHA = 0.85
MIN_ZORDER = 2.0
MAX_ZORDER = 3.0

def get_alpha_and_zorder(number_of_best_fits, number_of_best_fits_list):
    min_number_of_best_fits = min(number_of_best_fits_list)
    max_number_of_best_fits = max(number_of_best_fits_list)

    if min_number_of_best_fits != max_number_of_best_fits:
        alpha = np.interp(number_of_best_fits, [min_number_of_best_fits, max_number_of_best_fits], [MAX_ALPHA, MIN_ALPHA])
        zorder = np.interp(number_of_best_fits, [min_number_of_best_fits, max_number_of_best_fits], [MAX_ZORDER, MIN_ZORDER])
    else:
        alpha = (MIN_ALPHA + MAX_ALPHA)/2
        zorder = (MIN_ZORDER + MAX_ZORDER)/2
    return alpha, zorder

def get_source_label(source_name, number_of_best_fits):
    return f"{format_name(source_name)} ({number_of_best_fits} best fits)"

r"""Fnu - FX - Fp plots"""

def get_fluxes(
    config_path,
    best_fits,
    neutrino_min_energy=None,
    neutrino_max_energy=None
):
    fluxes = []
    for source_name, combined_labels in best_fits.items():
        neutrino_source = neutrino_sources[source_name]

        luminosities = np.array([
            plot_and_calculate_luminosities(
                config_path=config_path,
                simulation_id=simulation_id,
                source_name=source_name,
                neutrino_min_energy=neutrino_min_energy,
                neutrino_max_energy=neutrino_max_energy,
                xray_after_absorption=False,
                print_and_show=False
            )
            for simulation_id in combined_labels["simulation_id"]
        ]).reshape(-1, 3)

        _, spectrum_conversion, _, _ = comoving_frame_luminosity_integrand2observer_frame_flux(redshift=neutrino_source["redshift"])

        Fnu, FX_0p3_10_keV, FX_15_55_keV = (luminosities * spectrum_conversion).T
        Fp = np.array(combined_labels["proton_injection_luminosity"]) * spectrum_conversion
        fluxes.append((source_name, Fnu, FX_0p3_10_keV, FX_15_55_keV, Fp))

    return fluxes

AX_W = 4.5# inches
AX_H = 4.5

SMALL_GAP = 0.15
LARGE_GAP = 0.7

MARGIN_LEFT = 1.0
MARGIN_RIGHT = 1.0
MARGIN_TOP = 0.5
MARGIN_BOTTOM = 2.0# for legend

COLORS = ["k", "r", "c", "b", "burlywood", "blueviolet"]
MARKERS = ["o", "^", "v", "s", "D", "p"]

FX_LABELS = {
    "FX_0p3_10_keV": r"F_{X, \mathrm{0.3 - 10\ keV}}",
    "FX_15_55_keV": r"F_{X, \mathrm{15 - 55\ keV}}",
}
FP_LABEL = r"F_p"

def get_Fnu_label(neutrino_min_energy, neutrino_max_energy):
    if neutrino_min_energy is None and neutrino_max_energy is None:
        return r"F_\nu"
    elif neutrino_min_energy == 0.3e12 and neutrino_max_energy == 100e12:
        return r"F_{\nu, \mathrm{0.3 - 100\ TeV}}"
    raise ValueError(f"Unsupported neutrino energy range: {neutrino_min_energy} - {neutrino_max_energy}")

def Fnu_FX_Fp_plot(
    fluxes,
    config_path,
    neutrino_min_energy=None,
    neutrino_max_energy=None
):
    fig_w = MARGIN_LEFT + AX_W + MARGIN_RIGHT
    fig_h = (MARGIN_BOTTOM +
             AX_H +             # ax4
             LARGE_GAP +
             AX_H +             # ax3
             SMALL_GAP +
             AX_H +             # ax2
             SMALL_GAP +
             AX_H +             # ax1
             MARGIN_TOP)

    fig = plt.figure(figsize=(fig_w, fig_h))

    ax4_bottom = MARGIN_BOTTOM
    ax4 = fig.add_axes([MARGIN_LEFT / fig_w, ax4_bottom / fig_h, AX_W / fig_w, AX_H / fig_h])
    ax3_bottom = ax4_bottom + AX_H + LARGE_GAP
    ax3 = fig.add_axes([MARGIN_LEFT / fig_w, ax3_bottom / fig_h, AX_W / fig_w, AX_H / fig_h])
    ax2_bottom = ax3_bottom + AX_H + SMALL_GAP
    ax2 = fig.add_axes([MARGIN_LEFT / fig_w, ax2_bottom / fig_h, AX_W / fig_w, AX_H / fig_h])
    ax1_bottom = ax2_bottom + AX_H + SMALL_GAP
    ax1 = fig.add_axes([MARGIN_LEFT / fig_w, ax1_bottom / fig_h, AX_W / fig_w, AX_H / fig_h])

    ax1.sharex(ax3)
    ax2.sharex(ax3)

    number_of_best_fits_list = [Fnu.shape[0] for _, Fnu, _, _, _ in fluxes]

    all_Fnu = []
    all_FX_0p3_10_keV = []
    all_FX_15_55_keV = []
    all_Fp = []
    weights_equal = []
    weights_averaged = []

    for i, (source_name, Fnu, FX_0p3_10_keV, FX_15_55_keV, Fp) in enumerate(fluxes):
        number_of_best_fits = Fnu.shape[0]
        alpha, zorder = get_alpha_and_zorder(number_of_best_fits, number_of_best_fits_list)
        style = dict(facecolors="none", edgecolors=COLORS[i], marker=MARKERS[i], alpha=alpha, s=40, label=get_source_label(source_name, number_of_best_fits), zorder=zorder)

        ax1.scatter(Fnu, FX_0p3_10_keV, **style)
        ax2.scatter(Fnu, FX_15_55_keV, **style)
        ax3.scatter(Fnu, Fp, **style)
        ax4.scatter(FX_0p3_10_keV, FX_15_55_keV, **style)

        all_Fnu.extend(Fnu)
        all_FX_0p3_10_keV.extend(FX_0p3_10_keV)
        all_FX_15_55_keV.extend(FX_15_55_keV)
        all_Fp.extend(Fp)
        weights_equal.extend([1.0] * number_of_best_fits)
        weights_averaged.extend([np.reciprocal(float(number_of_best_fits))] * number_of_best_fits)

    all_Fnu = np.array(all_Fnu)
    all_FX_0p3_10_keV = np.array(all_FX_0p3_10_keV)
    all_FX_15_55_keV = np.array(all_FX_15_55_keV)
    all_Fp = np.array(all_Fp)
    weights_equal = np.array(weights_equal)
    weights_averaged = np.array(weights_averaged)

    def perform_and_plot_fit(ax, x_data, y_data, x_label, y_label):
        log_x = np.log10(x_data)
        log_y = np.log10(y_data)

        log_x_fit = np.linspace(-14, -6, 200)

        # 1. Equal weights
        p_eq = np.polyfit(log_x, log_y, 1, w=weights_equal)
        y_fit_eq = 10**(p_eq[0] * log_x_fit + p_eq[1])
        ax.plot(10**log_x_fit, y_fit_eq, color="k", linestyle="-", linewidth=1.5, zorder=1.0)

        # 2. Source-averaged weights
        p_avg = np.polyfit(log_x, log_y, 1, w=weights_averaged)
        y_fit_avg = 10**(p_avg[0] * log_x_fit + p_avg[1])
        ax.plot(10**log_x_fit, y_fit_avg, color="gray", linestyle="--", linewidth=1.5, zorder=1.0)

        ax.text(1.02, 0.0, rf"$\log_{{10}}({y_label}) = {p_eq[0]:.2f} \log_{{10}}({x_label}) {p_eq[1]:+.2f}$ (per best fit)",
                transform=ax.transAxes, color="k", fontsize=11,
                verticalalignment="bottom", horizontalalignment="left", rotation=90)
        ax.text(1.07, 0.0, rf"$\log_{{10}}({y_label}) = {p_avg[0]:.2f} \log_{{10}}({x_label}) {p_avg[1]:+.2f}$ (per source)",
                transform=ax.transAxes, color="gray", fontsize=11,
                verticalalignment="bottom", horizontalalignment="left", rotation=90)

    Fnu_label = get_Fnu_label(neutrino_min_energy, neutrino_max_energy)
    FX_0p3_10_keV_label = FX_LABELS["FX_0p3_10_keV"]
    FX_15_55_keV_label = FX_LABELS["FX_15_55_keV"]

    perform_and_plot_fit(ax1, all_Fnu, all_FX_0p3_10_keV, Fnu_label, FX_0p3_10_keV_label)
    perform_and_plot_fit(ax2, all_Fnu, all_FX_15_55_keV, Fnu_label, FX_15_55_keV_label)
    perform_and_plot_fit(ax3, all_Fnu, all_Fp, Fnu_label, FP_LABEL)
    perform_and_plot_fit(ax4, all_FX_0p3_10_keV, all_FX_15_55_keV, FX_0p3_10_keV_label, FX_15_55_keV_label)

    for ax in [ax1, ax2, ax3, ax4]:
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.axis([1e-14, 1e-6, 1e-14, 1e-6])
        ax.set_box_aspect(1)

    plt.setp(ax1.get_xticklabels(), visible=False)
    plt.setp(ax2.get_xticklabels(), visible=False)

    ax1.set_ylabel(rf"${FX_0p3_10_keV_label}$ [erg/cm$^2$/s]", fontsize=12)
    ax2.set_ylabel(rf"${FX_15_55_keV_label}$ [erg/cm$^2$/s]", fontsize=12)
    ax3.set_ylabel(rf"${FP_LABEL}$ [erg/cm$^2$/s]", fontsize=12)
    ax3.set_xlabel(rf"${Fnu_label}$ [erg/cm$^2$/s]", fontsize=12)
    ax4.set_ylabel(rf"${FX_15_55_keV_label}$ [erg/cm$^2$/s]", fontsize=12)
    ax4.set_xlabel(rf"${FX_0p3_10_keV_label}$ [erg/cm$^2$/s]", fontsize=12)

    handles, labels = ax1.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.05), ncol=2, fontsize=12)

    run_name, _, _, _, _, _, _ = read_json(config_path)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/Fnu_FX_Fp_{run_name}.pdf", dpi=600)
    plt.show()

def Fnu_Fp_cmap_of_FX_plot(
    fluxes,
    config_path,
    xray_band="FX_0p3_10_keV",
    neutrino_min_energy=None,
    neutrino_max_energy=None
):
    if xray_band not in FX_LABELS:
        raise ValueError(f"Unsupported xray_band: {xray_band}. Choose from {list(FX_LABELS)}")

    fig_w = MARGIN_LEFT + AX_W + MARGIN_RIGHT
    fig_h = MARGIN_BOTTOM + AX_H + MARGIN_TOP

    fig = plt.figure(figsize=(fig_w, fig_h))
    ax = fig.add_axes([MARGIN_LEFT / fig_w, MARGIN_BOTTOM / fig_h, AX_W / fig_w, AX_H / fig_h])

    number_of_best_fits_list = [Fnu.shape[0] for _, Fnu, _, _, _ in fluxes]

    cmap_norm = plt.matplotlib.colors.LogNorm(vmin=1e-12, vmax=1e-6)
    for i, (source_name, Fnu, FX_0p3_10_keV, FX_15_55_keV, Fp) in enumerate(fluxes):
        number_of_best_fits = Fnu.shape[0]
        alpha, zorder = get_alpha_and_zorder(number_of_best_fits, number_of_best_fits_list)

        if source_name in ["NGC_1068", "TXS_0506p056", "NGC_4151", "CGCG_420m015"]:
            edgecolors = "black"
            linewidths = 1.0
        else:
            edgecolors = "none"
            linewidths = 0.0

        ax.scatter(
            Fnu,
            Fp,
            c=FX_0p3_10_keV if xray_band == "FX_0p3_10_keV" else FX_15_55_keV,
            cmap="plasma",
            norm=cmap_norm,
            marker=MARKERS[i],
            alpha=alpha,
            s=40,
            label=get_source_label(source_name, number_of_best_fits),
            zorder=zorder,
            edgecolors=edgecolors,
            linewidths=linewidths
        )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.axis([1e-14, 1e-6, 1e-14, 1e-6])
    ax.set_box_aspect(1)

    # Contours of Fnu / Fp
    log_F_grid = np.linspace(-14, -6, 200)
    log_Fnu_grid, log_Fp_grid = np.meshgrid(log_F_grid, log_F_grid)
    log_ratio_levels = [-5, -4, -3, -2, -1, 0]
    ratio_labels = ["1" if log_ratio == 0 else rf"10^{{{log_ratio}}}" for log_ratio in log_ratio_levels]
    contours = ax.contour(
        10**log_Fnu_grid,
        10**log_Fp_grid,
        log_Fnu_grid - log_Fp_grid,
        levels=log_ratio_levels,
        colors="gray",
        linestyles="--",
        linewidths=1.0,
        zorder=0.5
    )
    # labels are at Fnu = 1e-13
    ax.clabel(
        contours,
        fmt={level: rf"$F_\nu / F_p = {ratio_label}$" for level, ratio_label in zip(contours.levels, ratio_labels)},
        manual=[(1e-13, 10.0**(-13 - log_ratio)) for log_ratio in log_ratio_levels],
        fontsize=9
    )

    ax.set_xlabel(rf"${get_Fnu_label(neutrino_min_energy, neutrino_max_energy)}$ [erg/cm$^2$/s]", fontsize=12)
    ax.set_ylabel(rf"${FP_LABEL}$ [erg/cm$^2$/s]", fontsize=12)

    cbar_w = 0.1
    cbar_h = AX_H * 0.75
    cbar_x = MARGIN_LEFT + AX_W + 0.05
    cbar_y = MARGIN_BOTTOM + (AX_H - cbar_h) / 2
    cax = fig.add_axes([cbar_x / fig_w, cbar_y / fig_h, cbar_w / fig_w, cbar_h / fig_h])
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=cmap_norm)
    sm.set_array([])# Required for older matplotlib versions
    cbar = fig.colorbar(sm, cax=cax, orientation="vertical")
    cbar.set_label(rf"${FX_LABELS[xray_band]}$ [erg/cm$^2$/s]", fontsize=10)

    handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.15), ncol=2, fontsize=12)

    run_name, _, _, _, _, _, _ = read_json(config_path)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/Fnu_Fp_cmap_of_{xray_band}_{run_name}.pdf", dpi=600)
    plt.show()

r"""Diffuse flux fitting plot"""

def fit_diffuse_flux(observation_method, x, y):
    if observation_method not in DIFFUSE_FLUX_PATHS:
        raise ValueError("observation_method must be 'Combined Fit' or 'MESE'.")
    df = pd.read_csv(DIFFUSE_FLUX_PATHS[observation_method])

    energy = df["Energy [TeV]"].values * u.TeV.to(u.eV)

    flux_unit_gev = 1e-8 * u.GeV / (u.cm**2 * u.s * u.sr)
    flux_unit_erg = u.erg / (u.cm**2 * u.s * u.sr)

    FLAVOR_AND_ALL_SKY = 3.0 * (4.0 * np.pi)

    data_flux = (df["Flux [10^-8 GeV cm^-2 s^-1 sr^-1]"].values * flux_unit_gev).to(flux_unit_erg).value
    data_flux *= FLAVOR_AND_ALL_SKY
    data_flux_ll = (df["Flux LL [10^-8 GeV cm^-2 s^-1 sr^-1]"].values * flux_unit_gev).to(flux_unit_erg).value
    data_flux_ll *= FLAVOR_AND_ALL_SKY
    data_flux_ul = (df["Flux UL [10^-8 GeV cm^-2 s^-1 sr^-1]"].values * flux_unit_gev).to(flux_unit_erg).value
    data_flux_ul *= FLAVOR_AND_ALL_SKY

    y_interp = np.exp(np.interp(np.log(energy), np.log(x), np.log(y)))

    is_ul = (df["flag"] == "UL").values

    def loss(log_multiplier):
        model_flux = exp10(log_multiplier) * y_interp

        # 1. Contribution from upper limits: penalize only if model exceeds the upper limit
        sigma_ul = data_flux_ul - data_flux_ll
        chi2_ul = np.where((model_flux > data_flux_ul) & is_ul, ((model_flux - data_flux_ul) / sigma_ul)**2, 0.0)

        # 2. Contribution from normal detections: use piecewise/asymmetric Gaussian errors
        sigma_normal = np.where(model_flux > data_flux, data_flux_ul - data_flux, data_flux - data_flux_ll)
        chi2_normal = np.where(~is_ul, ((model_flux - data_flux) / sigma_normal)**2, 0.0)

        return np.sum(chi2_ul) + np.sum(chi2_normal)

    x0 = np.log10([np.mean(data_flux) / np.mean(y_interp)])
    result = minimize(loss, x0=x0, bounds=[(None, None)], method='L-BFGS-B')
    multiplier = exp10(result.x[0])
    chi2 = result.fun

    return multiplier, chi2

def diffuse_flux_fitting_plot(config_path, best_fits, cosmic_ray=True, excluded_source_names=[]):
    """
    If cosmic_ray is False, the cosmic ray flux and the proton fluxes are not plotted.
    The sources in excluded_source_names (e.g. ["TXS_0506p056"]) are not plotted or included in the per source average fitted to the diffuse flux.
    """
    unknown_source_names = [source_name for source_name in excluded_source_names if source_name not in best_fits]
    if unknown_source_names:
        raise ValueError(f"Unknown source names in excluded_source_names: {unknown_source_names}. Choose from {list(best_fits)}")

    plt.figure(figsize=(8, 6))

    number_of_best_fits_list = [len(combined_labels) for source_name, combined_labels in best_fits.items() if source_name not in excluded_source_names]

    global_neutrino_energy_grid = np.logspace(9, 18, 500)
    total_weighted_neutrino_flux = np.zeros_like(global_neutrino_energy_grid)
    total_weighted_photon_flux = 0.0
    total_weighted_proton_flux = 0.0

    for i, (source_name, combined_labels) in enumerate(best_fits.items()):
        # i also counts the excluded sources, so that each source keeps its color in COLORS
        if source_name in excluded_source_names:
            continue

        number_of_best_fits = len(combined_labels)
        alpha, zorder = get_alpha_and_zorder(number_of_best_fits, number_of_best_fits_list)
        label = get_source_label(source_name, number_of_best_fits)

        if number_of_best_fits == 0:
            plt.plot([], [], color=COLORS[i], alpha=alpha, label=label, zorder=zorder)
            continue

        weight = np.reciprocal(float(number_of_best_fits))

        for simulation_id in combined_labels["simulation_id"]:
            neutrino_energy_grid, neutrino_flux, photon_energy_grid, photon_flux, proton_energy_grid, proton_flux = plot_and_calculate_luminosities(
                config_path=config_path,
                simulation_id=simulation_id,
                source_name=source_name,
                print_and_show=True,
                diffuse_flux=True,
                flux_color=COLORS[i],
                flux_alpha=alpha,
                flux_label=label,
                flux_zorder=zorder,
                plot_proton_flux=cosmic_ray
            )

            interp_log_neutrino_flux = np.interp(np.log10(global_neutrino_energy_grid), np.log10(neutrino_energy_grid), np.log10(neutrino_flux), left=-100, right=-100)
            total_weighted_neutrino_flux += 10**interp_log_neutrino_flux * weight

            total_weighted_photon_flux = total_weighted_photon_flux + photon_flux * weight
            total_weighted_proton_flux = total_weighted_proton_flux + proton_flux * weight

    chi2s = {}
    active_sources_count = sum(1 for number_of_best_fits in number_of_best_fits_list if number_of_best_fits > 0)
    if active_sources_count > 0:
        average_neutrino_flux = total_weighted_neutrino_flux / active_sources_count
        average_photon_flux = total_weighted_photon_flux / active_sources_count
        average_proton_flux = total_weighted_proton_flux / active_sources_count
        plt.plot(
            global_neutrino_energy_grid,
            average_neutrino_flux,
            color="darkolivegreen",
            linewidth=5.0,
            label=r"Per Source Average $\nu$ Flux ($\nu + \bar{\nu}$ all flavors)",
            zorder=4.0
        )
        if cosmic_ray:
            plt.plot(
                proton_energy_grid,
                average_proton_flux,
                color="darkolivegreen",
                linestyle="dashdot",
                linewidth=5.0,
                label=r"Per Source Average $p$ Flux",
                zorder=4.0
            )
            plot_cosmic_ray(particle_type="AllParticles")
        for observation_method in ["Combined Fit", "MESE"]:
            color = DIFFUSE_FLUX_COLOR_DIR[observation_method]
            plot_diffuse_neutrino_flux(observation_method, color)

            multiplier, chi2 = fit_diffuse_flux(observation_method, global_neutrino_energy_grid, average_neutrino_flux)
            plt.plot(
                global_neutrino_energy_grid,
                average_neutrino_flux * multiplier,
                color=color,
                linewidth=5.0,
                label=(
                    r"Per Source Average $\nu$ Flux ($\nu + \bar{\nu}$ all flavors) "
                    rf"multiplied by ${multiplier:.2f}$ ($\chi^2 = {chi2:.2f}$ for {observation_method} all sky)"
                ),
                zorder=4.0
            )
            if cosmic_ray:
                plt.plot(
                    proton_energy_grid,
                    average_proton_flux * multiplier,
                    color=color,
                    linestyle="dashdot",
                    linewidth=5.0,
                    label=rf"Per Source Average $p$ Flux multiplied by ${multiplier:.2f}$",
                    zorder=4.0
                )
            chi2s[observation_method] = format_name(f"{chi2:.2f}")

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E$ [eV]")
    plt.ylabel(r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]")
    plt.axis([1e9, 1e18, 1e-15, 1e-3 if cosmic_ray else 1e-8])

    plt.tight_layout()
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys(), loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=1, fontsize=10)

    run_name, _, _, _, _, _, _ = read_json(config_path)
    chi2s_name = "_".join(chi2s.get(observation_method, "nan") for observation_method in ["Combined Fit", "MESE"])
    cosmic_ray_name = "_with_cosmic_ray" if cosmic_ray else ""
    excluded_name = "_excluding_" + "_".join(excluded_source_names) if excluded_source_names else ""
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/diffuse_flux_fitting_{run_name}_{chi2s_name}{cosmic_ray_name}{excluded_name}.pdf", dpi=600, bbox_inches="tight")
    plt.show()

r"""Parameters correlation plot"""

def parameters_correlation_plot(parameters_plotted, config_path, best_fits):
    run_name, _, _, _, _, parameter_configs, _ = read_json(config_path)
    config_map = {cfg["name"]: cfg for cfg in parameter_configs}

    number_of_parameters_plotted = len(parameters_plotted)
    fig, axes = plt.subplots(
        number_of_parameters_plotted,
        number_of_parameters_plotted,
        figsize=(20, 20),
        sharex="col",
        layout="constrained"
    )

    number_of_best_fits_list = [len(combined_labels) for combined_labels in best_fits.values()]

    for i, (source_name, combined_labels) in enumerate(best_fits.items()):
        number_of_best_fits = len(combined_labels)
        alpha, zorder = get_alpha_and_zorder(number_of_best_fits, number_of_best_fits_list)
        label = get_source_label(source_name, number_of_best_fits)

        for row_idx in range(number_of_parameters_plotted):
            for col_idx in range(number_of_parameters_plotted):
                ax = axes[row_idx, col_idx]

                # the upper triangle is left empty
                if col_idx > row_idx:
                    ax.set_visible(False)
                    continue

                ax.set_box_aspect(1)

                param_x, param_y = parameters_plotted[col_idx], parameters_plotted[row_idx]

                config_x = config_map[param_x]
                if config_x["distribution"] == "logarithmic":
                    ax.set_xscale("log")
                ax.set_xlim(config_x["low"], config_x["high"])

                x_data, y_data = combined_labels[param_x], combined_labels[param_y]

                if row_idx != col_idx:
                    # off-diagonal
                    config_y = config_map[param_y]
                    if config_y["distribution"] == "logarithmic":
                        ax.set_yscale("log")
                    ax.set_ylim(config_y["low"], config_y["high"])
                    ax.scatter(
                        x_data,
                        y_data,
                        facecolors="none",
                        edgecolors=COLORS[i],
                        marker=MARKERS[i],
                        alpha=alpha,
                        s=40,
                        label=label if (row_idx == number_of_parameters_plotted - 1 and col_idx == 0) else "",
                        zorder=zorder
                    )
                    if col_idx > 0:
                        ax.yaxis.set_visible(False)
                else:
                    # diagonal
                    ax.set_yscale("log")
                    ax.set_ylim(1e-1, 1e3)
                    ax.yaxis.tick_right()
                    ax.yaxis.set_label_position("right")
                    ax.set_ylabel("Counts", fontsize=15)
                    if len(combined_labels) == 0:
                        continue
                    distinct_values = x_data.dropna().unique()
                    if len(distinct_values) == 1:
                        val = distinct_values[0]
                        if val == 0:
                            hist_range = (-1, 1)
                        else:
                            hist_range = (val * 0.9, val * 1.1) if val > 0 else (val * 1.1, val * 0.9)
                        ax.hist(x_data, bins=50, range=hist_range, histtype="step", color=COLORS[i], zorder=zorder)
                    elif len(distinct_values) > 1:
                        ax.hist(x_data, bins=50, histtype="step", color=COLORS[i], zorder=zorder)

                if row_idx == number_of_parameters_plotted - 1:
                    ax.set_xlabel(PARAMETER_LATEX_LABELS.get(param_x, param_x), fontsize=15)
                if col_idx == 0 and row_idx != 0:
                    ax.set_ylabel(PARAMETER_LATEX_LABELS.get(param_y, param_y), fontsize=15)

    plt.tight_layout()
    fig.subplots_adjust(wspace=0.15, hspace=0.05)
    handles, labels = axes[number_of_parameters_plotted-1, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper right", bbox_to_anchor=(0.85, 0.85), ncol=2, fontsize=15)

    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/parameters_correlation_{run_name}.pdf", dpi=600, bbox_inches="tight")
    plt.show()

r"""Minimum radius - X-ray luminosity plot"""

def minR_LX_plot(config_path, filter_strategy, source_name="NGC_1068"):
    """The X-ray luminosities are before EBL absorption and Klein-Nishina absorption by the column density."""
    RELATIVE_RADIUS_LOWER_LIMITS = np.linspace(1.0, 10.0, 40)

    average_filter_results = []
    xray_0p3_10_keV_luminosities = []
    xray_15_55_keV_luminosities = []
    for relative_radius_lower_limit in RELATIVE_RADIUS_LOWER_LIMITS:
        combined_labels = show_best_fit(
            config_path=config_path,
            filter_strategy=filter_strategy,
            source_name=source_name,
            top_n=1,
            relative_radius_lower_limit=relative_radius_lower_limit,
            print_and_show=False,
            save_csv=False
        )
        average_filter_results.append(combined_labels["average_filter_result"].iloc[0])

        _, xray_0p3_10_keV_luminosity, xray_15_55_keV_luminosity = plot_and_calculate_luminosities(
            config_path=config_path,
            simulation_id=combined_labels["simulation_id"].iloc[0],
            source_name=source_name,
            print_and_show=False
        )
        xray_0p3_10_keV_luminosities.append(xray_0p3_10_keV_luminosity)
        xray_15_55_keV_luminosities.append(xray_15_55_keV_luminosity)

    fig, ax1 = plt.subplots()
    ax1.plot(
        RELATIVE_RADIUS_LOWER_LIMITS,
        xray_0p3_10_keV_luminosities,
        c="k",
        marker=".",
        label=r"$L_{\mathrm{X, 0.3 - 10\ keV}}$"
    )
    ax1.plot(
        RELATIVE_RADIUS_LOWER_LIMITS,
        xray_15_55_keV_luminosities,
        c="k",
        marker=".",
        label=r"$L_{\mathrm{X, 15 - 55\ keV}}$",
        linestyle="--"
    )
    ax1.set_yscale("log")
    ax1.set_xlabel(r"minimum $R/R_S$")
    ax1.set_ylabel(r"$L_X$ [erg/s]", color="k")
    ax1.tick_params(axis="y", labelcolor="k")

    ax2 = ax1.twinx()
    ax2.plot(
        RELATIVE_RADIUS_LOWER_LIMITS,
        average_filter_results,
        color="g",
        marker="*",
        label=r"Average Filter Result $\Delta$"
    )
    ax2.set_ylabel(r"Average Filter Result $\Delta$", color="g")
    ax2.tick_params(axis="y", labelcolor="g")

    plt.xlim(RELATIVE_RADIUS_LOWER_LIMITS.min(), RELATIVE_RADIUS_LOWER_LIMITS.max())
    fig.tight_layout()

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="lower right")

    run_name, _, _, _, _, _, _ = read_json(config_path)
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/minR_LX_{run_name}.pdf", dpi=600, bbox_inches="tight")
    plt.show()

if __name__ == "__main__":
    FILTER_STRATEGY = "default"
    RELATIVE_RADIUS_LOWER_LIMIT = 2.0
    AVERAGE_FILTER_RESULT_UPPER_LIMIT = 1e-3

    PARAMETERS_PLOTTED = [
        "mag_field",
        "radius",
        "proton_injection_luminosity",
        "proton_min_energy",
        "proton_max_energy_min_energy_ratio",
        "proton_spectral_index",
        "electron_injection_luminosity",
        "photon_injection_luminosity"
    ]

    RUNS = {
        f"{RUNS_DIR}/run_13.json": {
            "best_fit_overrides": {"TXS_0506p056": 6e-1, "NGC_4151": 1e-1, "CGCG_420m015": 1e-1},
            "plot_best_fit_fluxes": True,
            "parameters_plotted": PARAMETERS_PLOTTED,
            "paper_name": "A",
            "paper_description": r"$p \gamma$ only"
        },
        f"{RUNS_DIR}/run_15.json": {
            "best_fit_overrides": {"TXS_0506p056": 6e-1, "NGC_4151": 1e-1, "CGCG_420m015": 1e-1},
            "plot_best_fit_fluxes": False,
            "parameters_plotted": PARAMETERS_PLOTTED + ["pp_target_proton_density"],
            "paper_name": "B",
            "paper_description": r"$p \gamma$ and $pp$"
        }
    }

    print("---Best fit of each source simplified plot---")
    for config_path, run in RUNS.items():
        for source_name in SOURCE_NAMES:
            print(config_path, source_name)
            show_and_plot_best_fit(
                config_path=config_path,
                filter_strategy=FILTER_STRATEGY,
                source_name=source_name,
                average_filter_result_upper_limit=run["best_fit_overrides"].get(source_name, AVERAGE_FILTER_RESULT_UPPER_LIMIT),
                relative_radius_lower_limit=RELATIVE_RADIUS_LOWER_LIMIT,
                plot_fluxes=run["plot_best_fit_fluxes"]
            )

    print("---Best fit tables from the CSV files saved above---")
    write_best_fit_tables(
        runs=RUNS,
        filter_strategy=FILTER_STRATEGY,
        average_filter_result_upper_limit=AVERAGE_FILTER_RESULT_UPPER_LIMIT,
        relative_radius_lower_limit=RELATIVE_RADIUS_LOWER_LIMIT
    )

    print("---Best fit of NGC 1068 full plot---")
    show_and_plot_best_fit(
        config_path=f"{RUNS_DIR}/run_13.json",
        filter_strategy=FILTER_STRATEGY,
        source_name="NGC_1068",
        average_filter_result_upper_limit=AVERAGE_FILTER_RESULT_UPPER_LIMIT,
        relative_radius_lower_limit=RELATIVE_RADIUS_LOWER_LIMIT,
        simplified_plot=False
    )

    print("---Best fits of each source in each run---")
    best_fits_of_runs = {
        config_path: get_best_fits_of_all_sources(
            config_path=config_path,
            filter_strategy=FILTER_STRATEGY,
            average_filter_result_upper_limit=AVERAGE_FILTER_RESULT_UPPER_LIMIT,
            relative_radius_lower_limit=RELATIVE_RADIUS_LOWER_LIMIT,
            average_filter_result_upper_limit_overrides=run["best_fit_overrides"]
        )
        for config_path, run in RUNS.items()
    }

    print("---Fnu - FX - Fp plot---")
    for config_path, best_fits in best_fits_of_runs.items():
        fluxes = get_fluxes(config_path=config_path, best_fits=best_fits)
        Fnu_FX_Fp_plot(fluxes=fluxes, config_path=config_path)
        for xray_band in ["FX_0p3_10_keV", "FX_15_55_keV"]:
            Fnu_Fp_cmap_of_FX_plot(fluxes=fluxes, config_path=config_path, xray_band=xray_band)

    print("---diffuse flux fitting---")
    for config_path, best_fits in best_fits_of_runs.items():
        diffuse_flux_fitting_plot(config_path=config_path, best_fits=best_fits, cosmic_ray=False)

    print("---Parameter correlation plot---")
    for config_path, best_fits in best_fits_of_runs.items():
        parameters_correlation_plot(
            parameters_plotted=RUNS[config_path]["parameters_plotted"],
            config_path=config_path,
            best_fits=best_fits
        )

    print("---minR - LX of NGC 1068 plot---")
    for config_path in RUNS:
        minR_LX_plot(config_path=config_path, filter_strategy=FILTER_STRATEGY)