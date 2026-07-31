import numpy as np

def neutrino_luminosity_integrand_filter(
    source_name_am3_neutrino_grid_indices,
    source_name_neutrino_luminosity_integrand_low,
    source_name_neutrino_luminosity_integrand_up,
    simulation_neutrino_luminosity_integrand
):
    target = simulation_neutrino_luminosity_integrand[source_name_am3_neutrino_grid_indices]
    target = np.where(target > 0, target, 1e-40)# floor value 1e-40

    diffs = np.zeros_like(target, dtype=float)

    above_mask = target > source_name_neutrino_luminosity_integrand_up
    diffs[above_mask] = np.log10(target[above_mask]) - np.log10(source_name_neutrino_luminosity_integrand_up[above_mask])

    below_mask = target < source_name_neutrino_luminosity_integrand_low
    diffs[below_mask] = np.log10(source_name_neutrino_luminosity_integrand_low[below_mask]) - np.log10(target[below_mask])

    return np.sum(diffs)

def photon_luminosity_integrand_filter(
    source_name_am3_photon_grid_indices,
    source_name_photon_luminosity_integrand_up,
    simulation_photon_luminosity_integrand
):
    target = simulation_photon_luminosity_integrand[source_name_am3_photon_grid_indices]
    diffs = np.zeros_like(target, dtype=float)

    mask = target > source_name_photon_luminosity_integrand_up
    diffs[mask] = np.log10(target[mask]) - np.log10(source_name_photon_luminosity_integrand_up[mask])

    return np.sum(diffs)