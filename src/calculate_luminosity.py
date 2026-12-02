import numpy as np
import astropy.units as u
import astropy.constants as const

from .redshift_absorption import comoving_frame_luminosity_integrand2observer_frame_flux, comoving_frame_density2comoving_frame_luminostiy_integrand

def calculate_luminosity(
    particle_type,
    result_am3,
    redshift,
    column_density=None,
    apply_absorption=True,
    min_energy=None,
    max_energy=None,
    print_and_show=True
):
    """
    For photons, apply_absorption applies EBL absorption and Klein-Nishina absorption by column_density [cm^-2],
    i.e. the luminosity is calculated from the observed flux. It's ignored for neutrinos.
    min_energy and max_energy [eV] are in the observer frame, and the luminosity is integrated over the comoving frame energy,
    so the flux in that band is luminosity / (4 pi d_L^2).
    """
    if particle_type == "photon" and apply_absorption and column_density is None:
        raise ValueError("column_density must be provided when apply_absorption is True for photons.")

    energy_conversion, _, ebl_absorption, nh_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame",
        column_density=column_density
    )
    radius = const.c.cgs.value * result_am3.get_escape_timescale()
    spectrum_conversion = comoving_frame_density2comoving_frame_luminostiy_integrand(radius)

    if particle_type == "neutrino":
        comoving_frame_energy_grid = result_am3.get_egrid_neutrinos()
        luminosity_integrand = result_am3.get_neutrinos() * spectrum_conversion
    elif particle_type == "photon":
        comoving_frame_energy_grid = result_am3.get_egrid_photons()
        luminosity_integrand = result_am3.get_photons() * spectrum_conversion
        if apply_absorption:
            luminosity_integrand = luminosity_integrand * ebl_absorption * nh_absorption
    else:
        raise ValueError(f"Invalid particle type '{particle_type}' provided. Expected one of: 'neutrino', 'photon'.")

    observer_frame_energy_grid = comoving_frame_energy_grid * energy_conversion
    lower = min_energy if min_energy is not None else observer_frame_energy_grid[0]
    upper = max_energy if max_energy is not None else observer_frame_energy_grid[-1]
    mask = (observer_frame_energy_grid >= lower) & (observer_frame_energy_grid <= upper)

    luminosity = np.trapezoid(luminosity_integrand[mask], comoving_frame_energy_grid[mask])
    luminosity *= u.eV.to(u.erg)

    if print_and_show:
        print(f"{particle_type} luminosity is {luminosity:.2e} erg/s over [{lower:.2e}, {upper:.2e}] eV.")

    return luminosity