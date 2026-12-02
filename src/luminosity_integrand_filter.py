import numpy as np

def neutrino_luminosity_integrand_filter(
    source_name_am3_neutrino_grid_indices,
    source_name_neutrino_luminosity_integrand_low,
    source_name_neutrino_luminosity_integrand_up,
    simulation_neutrino_luminosity_integrand
):
    number_of_points = len(source_name_am3_neutrino_grid_indices)

    target = simulation_neutrino_luminosity_integrand[..., source_name_am3_neutrino_grid_indices]
    target = np.where(target > 0, target, 1e-40)# floor value 1e-40

    low = np.broadcast_to(source_name_neutrino_luminosity_integrand_low, target.shape)
    up = np.broadcast_to(source_name_neutrino_luminosity_integrand_up, target.shape)

    diffs = np.zeros_like(target, dtype=float)

    above_mask = target > up
    diffs[above_mask] = np.log10(target[above_mask]) - np.log10(up[above_mask])

    below_mask = target < low
    diffs[below_mask] = np.log10(low[below_mask]) - np.log10(target[below_mask])

    if number_of_points == 0:
        return np.zeros(target.shape[:-1])[()]
    return np.sum(diffs, axis=-1) / number_of_points

def photon_luminosity_integrand_filter(
    source_name_am3_photon_grid_indices,
    source_name_photon_luminosity_integrand_up,
    simulation_photon_luminosity_integrand
):
    number_of_points = len(source_name_am3_photon_grid_indices)

    target = simulation_photon_luminosity_integrand[..., source_name_am3_photon_grid_indices]

    up = np.broadcast_to(source_name_photon_luminosity_integrand_up, target.shape)

    diffs = np.zeros_like(target, dtype=float)

    mask = target > up
    diffs[mask] = np.log10(target[mask]) - np.log10(up[mask])

    if number_of_points == 0:
        return np.zeros(target.shape[:-1])[()]
    return np.sum(diffs, axis=-1) / number_of_points