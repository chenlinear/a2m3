r"""
Load observation data into common units: energy $E$ in the observer frame [eV] and flux $E^2 dN/dE$ [eV cm$^{-2}$ s$^{-1}$].

Photon observations are returned as a DataFrame with columns
"energy", "energy_err_low", "energy_err_up", "flux", "flux_err_low", "flux_err_up" and "is_ul".
"""

import re

import numpy as np
import pandas as pd
import astropy.units as u
from scipy.interpolate import interp1d

from .utils.neutrino_sources import neutrino_sources
from .utils.paths import DATA_DIR

# https://icecube.wisc.edu/data-releases/2022/11/evidence-for-neutrino-emission-from-the-nearby-active-galaxy-ngc-1068/
# https://arxiv.org/abs/2211.09972
ICECUBE_DATA_RELEASE_DIR = f"{DATA_DIR}/ps_data_release/resources"
ICECUBE_NEUTRINO_SPECTRUM_PATHS = {
    "NGC_1068": f"{ICECUBE_DATA_RELEASE_DIR}/Fig4_SED/ngc1068_spectrum_95.txt",
    "TXS_0506p056": f"{ICECUBE_DATA_RELEASE_DIR}/Fig5_Flux_Comparison/txs0506+056_spectrum_68.txt",
}

# photon catalogs that are not in the SED files from https://www.mmdc.am/
NON_SED_PHOTON_CATALOGS = {
    "NGC_1068": ["4FGL-DR2", "MAGIC"],
    "TXS_0506p056": [],
    "NGC_4151": ["Fermi_LAT"],
    "CGCG_420m015": ["Fermi_LAT"],
    "Circinus_Galaxy": [],
    "NGC_7469": ["Fermi_LAT"],
}

# Suffixes that select points of an SED catalog, e.g. "OUSXB_highest" is the highest flux point of the "OUSXB" catalog
CATALOG_SELECTORS = {
    "_leftmost_highest": lambda df: df[df["energy"] == df["energy"].min()].nlargest(1, "flux"),
    "_highest": lambda df: df.nlargest(1, "flux"),
    "_without_lowest_3": lambda df: df.drop(df.nsmallest(3, "flux").index),
    # 2nd, 4th and last points in order of increasing energy
    "_without_2nd_4th_and_rightmost": lambda df: df.drop(df.sort_values("energy").index[[1, 3, -1]]),
}

def column_to_eV(df, column):
    r"""Convert a column with header like "Flux [10^-7 MeV cm^-2 s^-1]" to eV (or eV cm^-2 s^-1 ...)"""
    unit = re.search(r"\[(.+)\]", column).group(1).strip()
    scale = 1.0
    prefix = re.match(r"10\^(-?\d+)\s+", unit)
    if prefix:
        scale = 10.0 ** int(prefix.group(1))
        unit = unit[prefix.end():]
    energy_unit = unit.split()[0]
    return df[column].to_numpy(dtype=float) * scale * u.Unit(energy_unit).to(u.eV)

def read_flux_table(path):
    """
    Read a csv with "Energy [...]", "Energy Low [...]", "Energy High [...]" columns,
    flux columns ("Flux [...]", "... LL [...]", "... UL [...]", "... Error [...]", all optional) and an optional "flag" column.
    """
    df = pd.read_csv(path)

    def find_column(keyword):
        return next((column for column in df.columns if keyword in column), None)

    energy_col = next(column for column in df.columns if column.startswith("Energy ["))
    energy_low_col = next(column for column in df.columns if column.startswith("Energy Low"))
    energy_high_col = next(column for column in df.columns if column.startswith("Energy High"))
    flux_col = find_column("Flux [")
    ll_col = find_column("LL")
    ul_col = find_column("UL")
    err_col = find_column("Error")

    if "flag" in df.columns:
        is_ul = df["flag"].astype(str).str.strip().eq("UL").to_numpy()
    else:
        is_ul = np.zeros(len(df), dtype=bool)

    ul = column_to_eV(df, ul_col) if ul_col else None
    flux = column_to_eV(df, flux_col) if flux_col else ul

    if flux_col and ll_col and ul_col:
        flux_err_low = flux - column_to_eV(df, ll_col)
        flux_err_up = ul - flux
    elif err_col:
        flux_err_low = flux_err_up = column_to_eV(df, err_col)
    else:
        flux_err_low = flux_err_up = np.zeros(len(df))

    # upper limits are stored in "flux" without error
    if ul is not None:
        flux = np.where(is_ul, ul, flux)

    energy = column_to_eV(df, energy_col)
    return pd.DataFrame({
        "energy": energy,
        "energy_err_low": energy - column_to_eV(df, energy_low_col),
        "energy_err_up": column_to_eV(df, energy_high_col) - energy,
        "flux": flux,
        "flux_err_low": np.where(is_ul, 0.0, flux_err_low),
        "flux_err_up": np.where(is_ul, 0.0, flux_err_up),
        "is_ul": is_ul,
    })

def interpolate_log_log(energy, *fluxes, number_of_points=200):
    log_energy = np.log10(energy)
    log_energy_dense = np.linspace(log_energy.min(), log_energy.max(), number_of_points)

    interpolated_fluxes = [
        10**interp1d(log_energy, np.log10(flux), kind="linear")(log_energy_dense)
        for flux in fluxes
    ]
    return (10**log_energy_dense, *interpolated_fluxes)

def load_neutrino_observation(source_name):
    """
    Return energy, best_fit, flux_low and flux_up of nu + nubar (all flavors). best_fit is None if it's not available.

    NGC 1068 and TXS 0506+056 are from https://arxiv.org/abs/2211.09972
    NGC 4151 and CGCG 420-015 are from https://arxiv.org/abs/2406.07601
    Circinus Galaxy is from https://arxiv.org/abs/2602.10208
    NGC 7469 is from https://arxiv.org/abs/2510.13403
    """
    if source_name in ICECUBE_NEUTRINO_SPECTRUM_PATHS:
        energy, best_fit, flux_low, flux_up = np.genfromtxt(ICECUBE_NEUTRINO_SPECTRUM_PATHS[source_name], skip_header=1).T
        # times 3.0 for all the flavors
        flux_conversion = 3.0 * u.TeV.to(u.eV)
        return energy * u.GeV.to(u.eV), best_fit * flux_conversion, flux_low * flux_conversion, flux_up * flux_conversion

    if source_name not in neutrino_sources:
        raise ValueError(f"Invalid source name '{source_name}' provided. Expected one of: {list(neutrino_sources)}.")

    df = pd.read_csv(f"{DATA_DIR}/{source_name}_neutrino.csv")
    energy, flux_low, flux_up = interpolate_log_log(
        column_to_eV(df, "Energy [GeV]"),
        column_to_eV(df, "Flux Low [GeV cm^-2 s^-1]"),
        column_to_eV(df, "Flux Up [GeV cm^-2 s^-1]")
    )
    return energy, None, flux_low, flux_up

def load_icecube_gamma_ray(catalog_name):
    """
    NGC 1068 gamma-ray data in https://arxiv.org/abs/2211.09972
    4FGL-DR2 is ref 33, 43 and MAGIC is ref 41 in 2211.09972
    """
    if catalog_name == "4FGL-DR2":
        (energy,
        flux,
        energy_err_low,
        energy_err_up,
        flux_err_low,
        flux_err_up,
        ul_flag) = np.genfromtxt(f"{ICECUBE_DATA_RELEASE_DIR}/Fig4_SED/gammaray_0.1_to_100_GeV.txt", skip_header=1).T
    elif catalog_name == "MAGIC":
        (energy,
        flux,
        energy_err_low,
        energy_err_up,
        ul_flag) = np.genfromtxt(f"{ICECUBE_DATA_RELEASE_DIR}/Fig4_SED/gammaray_above_200_GeV.txt", skip_header=1).T
        flux_err_low = flux_err_up = np.zeros_like(flux)
    else:
        raise ValueError(f"Invalid catalog name '{catalog_name}' provided. Expected one of: '4FGL-DR2', 'MAGIC'.")

    return pd.DataFrame({
        "energy": energy * u.GeV.to(u.eV),
        "energy_err_low": energy_err_low * u.GeV.to(u.eV),
        "energy_err_up": energy_err_up * u.GeV.to(u.eV),
        "flux": flux * u.TeV.to(u.eV),
        "flux_err_low": flux_err_low * u.TeV.to(u.eV),
        "flux_err_up": flux_err_up * u.TeV.to(u.eV),
        "is_ul": ul_flag == 1,
    })

def load_sed(source_name):
    """
    SED from https://www.mmdc.am/, with extra "catalog" and "band" columns. Return None if the source has no SED file.
    """
    neutrino_source = neutrino_sources[source_name]
    sed_path = neutrino_source.get("sed_path")
    if sed_path is None:
        return None

    df = pd.read_csv(sed_path)

    no_energy_err = np.zeros(len(df))
    return pd.DataFrame({
        "energy": (df["freq_hz"].to_numpy(dtype=float) * u.Hz).to_value(u.eV, equivalencies=u.spectral()),
        "energy_err_low": no_energy_err,
        "energy_err_up": no_energy_err,
        "flux": df["nufnu"].to_numpy(dtype=float) * u.erg.to(u.eV),
        "flux_err_low": df["nufnu_err"].to_numpy(dtype=float) * u.erg.to(u.eV),
        "flux_err_up": df["nufnu_err"].to_numpy(dtype=float) * u.erg.to(u.eV),
        "is_ul": df["is_ul"].astype(str).str.strip().str.lower().eq("true").to_numpy(),
        "catalog": df["catalog"].to_numpy(),
        "band": df["band"].to_numpy(),
    })

def load_photon_observation(source_name, catalog_name):
    """
    Fermi LAT data of CGCG 420-015 is from https://arxiv.org/abs/2511.06707
    Fermi LAT data of NGC 4151 is from https://arxiv.org/abs/2312.16089
    Fermi LAT data of NGC 7469 is from https://arxiv.org/abs/2510.19662
    Other catalogs are read from the SED file of the source.
    A catalog name ending with a suffix in CATALOG_SELECTORS returns only the selected points of that catalog.
    """
    if catalog_name in NON_SED_PHOTON_CATALOGS[source_name]:
        if catalog_name == "Fermi_LAT":
            return read_flux_table(f"{DATA_DIR}/{source_name}_gamma.csv")
        return load_icecube_gamma_ray(catalog_name)

    sed = load_sed(source_name)
    if sed is None:
        raise ValueError(f"Catalog '{catalog_name}' is not available for '{source_name}', which has no SED file.")

    selector = None
    for suffix, suffix_selector in CATALOG_SELECTORS.items():
        if catalog_name.endswith(suffix):
            catalog_name = catalog_name[:-len(suffix)]
            selector = suffix_selector
            break

    catalog_data = sed[sed["catalog"] == catalog_name]
    if catalog_data.empty:
        raise ValueError(
            f"Catalog '{catalog_name}' has no data in the SED file of '{source_name}'. "
            f"Available catalogs are: {sorted(sed['catalog'].unique())}."
        )
    if selector is not None:
        return selector(catalog_data)
    return catalog_data