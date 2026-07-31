import os
import requests

import numpy as np
import astropy.units as u
import astropy.constants as const
from astropy.cosmology import FlatLambdaCDM
from gammapy.modeling.models import EBLAbsorptionNormSpectralModel

def download_dominguez11_for_gammapy():
    url = "https://github.com/gammapy/gammapy-extra/raw/master/datasets/ebl/ebl_dominguez11.fits.gz"
    local_dir = "data/ebl"
    local_filename = os.path.join(local_dir, "ebl_dominguez11.fits.gz")

    # set environment variable
    os.environ["GAMMAPY_DATA"] = os.path.abspath("./data/")

    # if file exists, don't download
    if os.path.exists(local_filename):
        pass
    # if file does not exist, create directory and download
    else:
        os.makedirs(local_dir, exist_ok=True)

        try:
            response = requests.get(url)
            response.raise_for_status()
            with open(local_filename, 'wb') as f:
                f.write(response.content)
            print(f"EBL data saved as {local_filename}")
        except Exception as e:
            print(f"An error occurred during download: {e}")

def comoving_frame_luminosity_integrand2observer_frame_flux(redshift, energy_grid=None, energy_grid_in=None):
    download_dominguez11_for_gammapy()

    ABSORPTION_MODEL = EBLAbsorptionNormSpectralModel.read_builtin("dominguez", redshift=redshift)
    COSMO = FlatLambdaCDM(H0=70, Om0=0.3)

    # corona model has lorentz 1.0
    LORENTZ = 1.0
    energy_conversion = LORENTZ / (1.0 + redshift) 

    # 1/s -> 1/(cm2 s)
    luminosity_distance = COSMO.luminosity_distance(redshift).cgs.value
    luminosity_integrand_to_flux = 1.0/(4.0 * np.pi * luminosity_distance ** 2)
    spectrum_conversion = luminosity_integrand_to_flux * LORENTZ ** 4

    # eq 12 in 1007.1459, energy is in the rest frame at redshift z
    if energy_grid_in == None:
        ebl_absorption = None
    elif energy_grid_in == "comoving_frame":
        ebl_absorption = ABSORPTION_MODEL.evaluate(
            energy=energy_grid * energy_conversion * u.eV,
            redshift=redshift,
            alpha_norm=1.0
        )
    elif energy_grid_in == "observer_frame":
        ebl_absorption = ABSORPTION_MODEL.evaluate(
            energy=energy_grid * u.eV,
            redshift=redshift,
            alpha_norm=1.0
        )
    else:
        raise ValueError(f"Invalid energy grid in '{energy_grid_in}' provided. Expected one of: 'comoving_frame', 'observer_frame'.")

    return energy_conversion, spectrum_conversion, ebl_absorption

def radius2corona_radius(radius, schwarzschild_radius):
    r"""
    $\frac{4 \pi}{3} r^3 = \frac{4 \pi}{3} R^3 - \frac{4 \pi}{3} R_S^3$
    where $r$ is the radius of the fictional sphere, $R$ is the corona radius and $R_S$ is Schwarzschild radius
    """
    if schwarzschild_radius is None or schwarzschild_radius == 0.0:
        return radius
    else:
        corona_radius = (radius**3 + schwarzschild_radius**3)**(1/3)
        return corona_radius

def corona_radius2radius(corona_radius, schwarzschild_radius):
    if schwarzschild_radius is None or schwarzschild_radius == 0.0:
        return corona_radius
    else:
        radius = (corona_radius**3 - schwarzschild_radius**3)**(1/3)
        return radius

def comoving_frame_density2comoving_frame_luminostiy_integrand(radius, schwarzschild_radius):
    corona_radius = radius2corona_radius(radius, schwarzschild_radius)
    spectrum_conversion = 4.0 * np.pi * corona_radius**2 * const.c.cgs.value
    return spectrum_conversion