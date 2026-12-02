import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u

from .utils.neutrino_sources import neutrino_sources
from .load_observation_data import load_neutrino_observation, load_photon_observation
from .plot import plot_neutrino_flux, plot_photon_flux, set_log_axes
from .redshift_absorption import comoving_frame_luminosity_integrand2observer_frame_flux

def get_interpolated_segments(target_grid, source_grid, source_values):
    interpolated_values = np.interp(target_grid, source_grid, source_values, left=0, right=0)
    active_indices = np.where(interpolated_values > 0)[0]
    active_interpolated_values = interpolated_values[active_indices]

    return active_indices, active_interpolated_values

def get_nearest_indices_on_target_array(target_array, source_array):
    idx = np.searchsorted(target_array, source_array, side="left")
    idx = np.clip(idx, 1, len(target_array) - 1)

    left = target_array[idx - 1]
    right = target_array[idx]
    mask = (source_array - left) < (right - source_array)

    active_indices = np.where(mask, idx - 1, idx)
    return active_indices

def convert_neutrino_observation(source_name, redshift, am3_egrid_neutrinos):
    r"""
    Convert the observer frame neutrino flux to the comoving frame luminosity integrand interpolated on am3 neutrino egrid.
    luminosity_integrand: $E^\prime dN/(dE^\prime dt^\prime) = E^2 dN/(dE dt dA) \times 4 \pi d_L^2 / E^\prime$,
    where $E$ is the observer frame energy and $E^\prime$ is the comoving frame energy.
    """
    energy, _, flux_low, flux_up = load_neutrino_observation(source_name)

    energy_conversion, spectrum_conversion, _, _ = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=energy,
        energy_grid_in="observer_frame"
    )
    comoving_frame_energy = energy / energy_conversion
    luminosity_integrand_low = flux_low / (comoving_frame_energy * spectrum_conversion)
    luminosity_integrand_up = flux_up / (comoving_frame_energy * spectrum_conversion)

    am3_neutrino_grid_indices, neutrino_luminosity_integrand_low = get_interpolated_segments(
        target_grid = am3_egrid_neutrinos,
        source_grid = comoving_frame_energy,
        source_values = luminosity_integrand_low
    )
    _, neutrino_luminosity_integrand_up = get_interpolated_segments(
        target_grid = am3_egrid_neutrinos,
        source_grid = comoving_frame_energy,
        source_values = luminosity_integrand_up
    )
    return am3_neutrino_grid_indices, neutrino_luminosity_integrand_low, neutrino_luminosity_integrand_up

def test_convert_neutrino_observation(result_am3, source_name):
    # larger redshift to make sure the transformation is correct
    REDSHIFT = 0.003355 * 1e5
    am3_egrid_neutrinos = result_am3.get_egrid_neutrinos()

    energy_conversion, spectrum_conversion, _, _ = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=REDSHIFT,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame"
    )

    am3_neutrino_grid_indices, neutrino_luminosity_integrand_low, neutrino_luminosity_integrand_up = convert_neutrino_observation(
        source_name = source_name,
        redshift = REDSHIFT,
        am3_egrid_neutrinos = am3_egrid_neutrinos
    )

    comoving_frame_energy = am3_egrid_neutrinos[am3_neutrino_grid_indices]
    for limit, neutrino_luminosity_integrand in (("lower", neutrino_luminosity_integrand_low), ("upper", neutrino_luminosity_integrand_up)):
        plt.scatter(
            comoving_frame_energy * energy_conversion,
            neutrino_luminosity_integrand * comoving_frame_energy * u.eV.to(u.erg) * spectrum_conversion,
            label=f"{limit} limit interpolated on am3 neutrino egrid",
        )
    plot_neutrino_flux(source_name)

    set_log_axes()
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=13, frameon=1, ncols=3)

    plt.show()

def convert_photon_observation(observation, redshift, column_density, am3_egrid_photons):
    """
    Convert the observer frame photon flux upper limit to the comoving frame luminosity integrand on the nearest am3 photon egrid,
    correcting for EBL absorption and Klein-Nishina absorption by the column density in the source.
    """
    energy = observation["energy"].to_numpy()
    flux_up = (observation["flux"] + observation["flux_err_up"]).to_numpy()

    energy_conversion, spectrum_conversion, ebl_absorption, nh_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=energy,
        energy_grid_in="observer_frame",
        column_density=column_density
    )
    comoving_frame_energy = energy / energy_conversion
    photon_luminosity_integrand_up = flux_up / (comoving_frame_energy * spectrum_conversion * ebl_absorption * nh_absorption)

    am3_photon_grid_indices = get_nearest_indices_on_target_array(
        target_array = am3_egrid_photons,
        source_array = comoving_frame_energy
    )
    return am3_photon_grid_indices, photon_luminosity_integrand_up

# half width of the energy window in which a top point must be the highest
TOP_POINTS_WINDOW_DEX = 0.25

def keep_top_observation_points(observation):
    """Keep only the points whose flux + flux_err_up is the highest within TOP_POINTS_WINDOW_DEX in energy."""
    log_energy = np.log10(observation["energy"].to_numpy())
    flux_up = (observation["flux"] + observation["flux_err_up"]).to_numpy()

    in_window = np.abs(log_energy[:, None] - log_energy[None, :]) <= TOP_POINTS_WINDOW_DEX
    window_max_flux_up = np.where(in_window, flux_up[None, :], -np.inf).max(axis=1)
    return observation[flux_up >= window_max_flux_up]

def keep_top_points_on_grid(am3_photon_grid_indices, photon_luminosity_integrand_up):
    """Keep only the highest upper limit on each am3 photon grid point."""
    unique_indices, inverse = np.unique(am3_photon_grid_indices, return_inverse=True)
    top_luminosity_integrand_up = np.full(len(unique_indices), -np.inf)
    np.maximum.at(top_luminosity_integrand_up, inverse, photon_luminosity_integrand_up)
    return unique_indices, top_luminosity_integrand_up

def convert_photon_observation_multiple_catalog_name(source_name, catalog_name_list, redshift, column_density, am3_egrid_photons):
    observations = [load_photon_observation(source_name, catalog_name) for catalog_name in catalog_name_list]

    # TXS 0506+056 has many overlapping MMDC observations, so only the top points are kept
    top_points_only = (source_name == "TXS_0506p056")
    if top_points_only:
        observations = [keep_top_observation_points(pd.concat(observations, ignore_index=True))]

    mappings = [
        convert_photon_observation(
            observation=observation,
            redshift=redshift,
            column_density=column_density,
            am3_egrid_photons=am3_egrid_photons
        )
        for observation in observations
    ]

    source_name_am3_photon_grid_indices = np.concatenate([mapping[0] for mapping in mappings])
    source_name_photon_luminosity_integrand_up = np.concatenate([mapping[1] for mapping in mappings])

    if top_points_only:
        return keep_top_points_on_grid(source_name_am3_photon_grid_indices, source_name_photon_luminosity_integrand_up)
    return source_name_am3_photon_grid_indices, source_name_photon_luminosity_integrand_up

def test_convert_photon_observation(result_am3, source_name, catalog_name_list):
    # larger redshift to make sure the transformation is correct,
    # but when redshift is too big ebl_absorption will be too big,
    # and photon_luminosity_integrand_up reaches float number lower limit,
    # causing the error to be too big
    REDSHIFT = 0.003355
    COLUMN_DENSITY = neutrino_sources[source_name]["column_density"]
    am3_egrid_photons = result_am3.get_egrid_photons()

    energy_conversion, spectrum_conversion, ebl_absorption, nh_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=REDSHIFT,
        energy_grid=am3_egrid_photons,
        energy_grid_in="comoving_frame",
        column_density=COLUMN_DENSITY
    )

    am3_photon_grid_indices, photon_luminosity_integrand_up = convert_photon_observation_multiple_catalog_name(
        source_name = source_name,
        catalog_name_list = catalog_name_list,
        redshift = REDSHIFT,
        column_density = COLUMN_DENSITY,
        am3_egrid_photons = am3_egrid_photons
    )

    comoving_frame_energy = am3_egrid_photons[am3_photon_grid_indices]
    absorption = ebl_absorption[am3_photon_grid_indices] * nh_absorption[am3_photon_grid_indices]
    plt.scatter(
        comoving_frame_energy * energy_conversion,
        photon_luminosity_integrand_up * comoving_frame_energy * u.eV.to(u.erg) * spectrum_conversion * absorption,
        label="upper limit on am3 photon egrid",
        c="k"
    )
    plot_photon_flux(source_name)

    set_log_axes()
    plt.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=13, frameon=1, ncols=3)
    plt.axis([1e2, 1e14, 1e-14, 1e-9])

    plt.show()