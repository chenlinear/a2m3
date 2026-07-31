import numpy as np
import astropy.units as u
import astropy.constants as const

from .redshift_ebl import comoving_frame_luminosity_integrand2observer_frame_flux, comoving_frame_density2comoving_frame_luminostiy_integrand

def calculate_luminosity(
    particle_type,
    result_am3,
    schwarzschild_radius,
    redshift,
    apply_ebl=True,
    min_energy=None,
    max_energy=None,
    print_and_show=True
):
    energy_conversion, _, ebl_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame"
    )
    radius = const.c.cgs.value * result_am3.get_escape_timescale()
    spectrum_conversion = comoving_frame_density2comoving_frame_luminostiy_integrand(radius, schwarzschild_radius)

    if particle_type == "neutrino":
        energy_grid = result_am3.get_egrid_neutrinos() * energy_conversion
        luminosity_integrand = result_am3.get_neutrinos() * spectrum_conversion
    elif particle_type == "photon":
        energy_grid = result_am3.get_egrid_photons() * energy_conversion
        luminosity_integrand = result_am3.get_photons() * spectrum_conversion
        if apply_ebl:
            luminosity_integrand *= ebl_absorption
    else:
        raise ValueError(f"Invalid particle type '{particle_type}' provided. Expected one of: 'neutrino', 'photon'.")

    lower = min_energy if min_energy is not None else energy_grid[0]
    upper = max_energy if max_energy is not None else energy_grid[-1]
    mask = (energy_grid >= lower) & (energy_grid <= upper)

    luminosity = np.trapezoid(luminosity_integrand[mask], energy_grid[mask])
    luminosity *= u.eV.to(u.erg)

    if print_and_show:
        print(f"{particle_type} luminosity is {luminosity:.2e} erg/s over [{lower:.2e}, {upper:.2e}] eV.")

    return luminosity