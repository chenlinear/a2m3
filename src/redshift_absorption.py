import os
import requests
from functools import lru_cache

import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.cosmology import FlatLambdaCDM
from gammapy.modeling.models import EBLAbsorptionNormSpectralModel

from .simulate.constants import ELECTRON_MASS_EV, THOMSON_CROSS_SECTION
from .utils.paths import DATA_DIR

def download_dominguez11_for_gammapy():
    url = "https://github.com/gammapy/gammapy-extra/raw/master/datasets/ebl/ebl_dominguez11.fits.gz"
    local_dir = f"{DATA_DIR}/ebl"
    local_filename = os.path.join(local_dir, "ebl_dominguez11.fits.gz")

    os.environ["GAMMAPY_DATA"] = DATA_DIR

    if os.path.exists(local_filename):
        pass
    else:
        os.makedirs(local_dir, exist_ok=True)
        try:
            response = requests.get(url)
            response.raise_for_status()
            with open(local_filename, "wb") as f:
                f.write(response.content)
            print(f"EBL data saved as {local_filename}")
        except Exception as e:
            print(f"An error occurred during download: {e}")

def klein_nishina_cross_section(energy):
    r"""
    Klein-Nishina total cross section [cm^2] of photons with energy [eV] on electrons at rest
    eq. 7.5 in Rybicki & Lightman
    $\sigma_{KN} = \frac{3}{4}\sigma_T \left[ \frac{1 + \epsilon}{\epsilon^3} \left( \frac{2 \epsilon(1 + \epsilon)}{1 + 2\epsilon} - \ln(1 + 2\epsilon) \right) + \frac{\ln(1 + 2\epsilon)}{2\epsilon} - \frac{1 + 3\epsilon}{(1 + 2\epsilon)^2} \right]$
    where $\epsilon = E / (m_e c^2)$.
    For $\epsilon < 10^{-4}$, the terms in the formula cancel and lose float precision,
    so eq. 7.6a in Rybicki & Lightman $\sigma_T (1 - 2\epsilon + 26\epsilon^2/5)$ is used instead.
    """
    epsilon = np.atleast_1d(np.asarray(energy, dtype=float)) / ELECTRON_MASS_EV
    cross_section = np.empty_like(epsilon)

    small = epsilon < 1e-4

    eps = epsilon[small]
    cross_section[small] = THOMSON_CROSS_SECTION * (1.0 - 2.0 * eps + 26.0 / 5.0 * eps**2)

    eps = epsilon[~small]
    log_term = np.log1p(2.0 * eps)
    cross_section[~small] = 0.75 * THOMSON_CROSS_SECTION * (
        (1.0 + eps) / eps**3 * (2.0 * eps * (1.0 + eps) / (1.0 + 2.0 * eps) - log_term)
        + log_term / (2.0 * eps)
        - (1.0 + 3.0 * eps) / (1.0 + 2.0 * eps)**2
    )

    return cross_section.reshape(np.shape(energy))

def column_density_absorption(energy, column_density):
    r"""
    $e^{-(\sigma_{KN}(E)) N_H}$ with energy $E$ [eV] in the source frame and column density $N_H$ [cm^-2]
    """
    if column_density is None or column_density == 0.0:
        return np.ones(np.shape(energy))
    else:
        return np.exp(-klein_nishina_cross_section(energy) * column_density)

COSMO = FlatLambdaCDM(H0=70, Om0=0.3)

@lru_cache(maxsize=None)
def get_ebl_absorption_model(redshift):
    download_dominguez11_for_gammapy()
    return EBLAbsorptionNormSpectralModel.read_builtin("dominguez", redshift=redshift)

@lru_cache(maxsize=None)
def get_luminosity_distance(redshift):
    return COSMO.luminosity_distance(redshift).cgs.value# cm

def comoving_frame_luminosity_integrand2observer_frame_flux(redshift, energy_grid=None, energy_grid_in=None, column_density=None):
    r"""
    Return energy_conversion, spectrum_conversion, ebl_absorption and nh_absorption.
    nh_absorption is the Klein-Nishina absorption $e^{-(\sigma_{KN}(E))}$ in the source with column_density $N_H$ [cm^-2],
    it's 1.0 if column_density is None.
    """
    # corona model has lorentz 1.0
    LORENTZ = 1.0
    energy_conversion = LORENTZ / (1.0 + redshift)

    # eV/s -> eV/(cm2 s): $E^2 dN/(dE dt dA) = E^\prime (E^\prime dN/(dE^\prime dt^\prime)) \Gamma^4 / (4 \pi d_L^2)$
    # with the observer frame energy $E$ and the comoving frame energy $E^\prime$,
    # eq. 24 in astro-ph/9905116 (Hogg 1999) and eq. 21 in 0802.1529 (Finke et al. 2008),
    # so spectrum_conversion must multiply $E^\prime$, not $E$
    luminosity_integrand_to_flux = 1.0 / (4.0 * np.pi * get_luminosity_distance(redshift) ** 2)
    spectrum_conversion = luminosity_integrand_to_flux * LORENTZ ** 4

    if energy_grid_in == None:
        return energy_conversion, spectrum_conversion, None, None
    elif energy_grid_in == "comoving_frame":
        observer_frame_energy = energy_grid * energy_conversion
    elif energy_grid_in == "observer_frame":
        observer_frame_energy = energy_grid
    else:
        raise ValueError(f"Invalid energy grid in '{energy_grid_in}' provided. Expected one of: None, 'comoving_frame', 'observer_frame'.")

    # EBL absorption e^{-tau(E, z)} with the optical depth of eq. 12 in 1007.1459 (Dominguez et al. 2011), E is the observer frame energy
    ebl_absorption = get_ebl_absorption_model(redshift).evaluate(
        energy=observer_frame_energy * u.eV,
        redshift=redshift,
        alpha_norm=1.0
    )
    # the column density is in the source, where photons have energy (1 + z) times the observer frame energy
    nh_absorption = column_density_absorption(observer_frame_energy * (1.0 + redshift), column_density)

    return energy_conversion, spectrum_conversion, ebl_absorption, nh_absorption

def radius2corona_radius(radius, schwarzschild_radius):
    r"""
    $\frac{4 \pi}{3} r^3 = \frac{4 \pi}{3} R^3 - \frac{4 \pi}{3} R_S^3$
    where $r$ is the radius of the fictional sphere, $R$ is the corona radius and $R_S$ is Schwarzschild radius
    """
    return (radius**3 + schwarzschild_radius**3)**(1/3)

def corona_radius2radius(corona_radius, schwarzschild_radius):
    return (corona_radius**3 - schwarzschild_radius**3)**(1/3)

def comoving_frame_density2comoving_frame_luminostiy_integrand(radius):
    r"""
    Escape rate $E^\prime dN/(dE^\prime dt^\prime) = (E^\prime dN/(dE^\prime dV^\prime)) V / t_{esc}$,
    with the same $V = \frac{4 \pi}{3} r^3$ and $t_{esc} = r / c$ as the injection in src/simulate/get_simulate_am3.py,
    so that in a pure escape steady state, the output luminosity equals the injection luminosity.
    """
    volume = 4.0 / 3.0 * np.pi * radius**3
    escape_timescale = radius / const.c.cgs.value
    return volume / escape_timescale