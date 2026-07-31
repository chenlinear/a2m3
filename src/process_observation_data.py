import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import astropy.units as u

from src.plot import interpolate_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469, plot_neutrino_flux, plot_photon_flux
from src.redshift_ebl import comoving_frame_luminosity_integrand2observer_frame_flux

def get_interpolated_segments(target_grid, source_grid, source_values):
    interpolated_values = np.interp(target_grid, source_grid, source_values, left=0, right=0)
    active_indices = np.where(interpolated_values > 0)[0]
    active_interpolated_values = interpolated_values[active_indices]

    return active_indices, active_interpolated_values

class ConvertNeutrinoObservation():
    def __init__(self, source_name, redshift):
        self._load_and_convert_unit(source_name)
        self._observer_frame_flux2comoving_frame_luminosity_integrand(redshift)

    def _load_and_convert_unit(self, source_name):
        if source_name == "NGC_1068":
            (E_bins,
            best_fit,
            low_95,
            up_95) = np.genfromtxt("data/ps_data_release/resources/Fig4_SED/ngc1068_spectrum_95.txt", skip_header=True).T

            self.E_bins = E_bins * u.GeV.to(u.eV)
            # times 3.0 for all the flavors
            self.low = low_95 * 3.0 * u.TeV.to(u.eV)
            self.up = up_95 * 3.0 * u.TeV.to(u.eV)
        elif source_name == "TXS_0506p056":
            (E_bins,
            best_fit,
            low_68,
            up_68) = np.genfromtxt("data/ps_data_release/resources/Fig5_Flux_Comparison/txs0506+056_spectrum_68.txt", skip_header=1).T

            self.E_bins = E_bins * u.GeV.to(u.eV)
            self.low = low_68 * 3.0 * u.TeV.to(u.eV)
            self.up = up_68 * 3.0 * u.TeV.to(u.eV)
        elif source_name == "NGC_4151" or "CGCG_420m015" or "Circinus_Galaxy" or "NGC_7469":
            df = pd.read_csv(f"./data/{source_name}_neutrino.csv")

            energy = np.array(df["Energy [GeV]"]) * u.GeV.to(u.eV)
            flux_low = np.array(df['Flux Low [GeV cm^-2 s^-1]']) * u.GeV.to(u.eV)
            flux_up = np.array(df['Flux Up [GeV cm^-2 s^-1]']) * u.GeV.to(u.eV)

            self.E_bins, self.low, self.up = interpolate_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(energy, flux_low, flux_up)
        else:
            raise ValueError(
                f"Invalid source name '{source_name}' provided."
                "Expected one of: 'NGC_1068', 'TXS_0506p056', 'NGC_4151', 'CGCG_420m015', 'Circinus_Galaxy', 'NGC_7469'."
            )

    def _observer_frame_flux2comoving_frame_luminosity_integrand(self, redshift):
        energy_conversion, spectrum_conversion, _ = comoving_frame_luminosity_integrand2observer_frame_flux(
            redshift=redshift,
            energy_grid=self.E_bins,
            energy_grid_in="observer_frame"
        )

        self.low /= self.E_bins * spectrum_conversion
        self.up /= self.E_bins * spectrum_conversion
        # do energy grid at the end!
        self.E_bins /= energy_conversion

    def interpolate_on_am3_egrid_neutrinos(self, am3_egrid_neutrinos):
        r"""
        luminosity_integrand: $EdN/(dE dt dA) \times 4 \pi d_L^2$
        """
        am3_neutrino_grid_indices, neutrino_luminosity_integrand_low = get_interpolated_segments(
            target_grid = am3_egrid_neutrinos,
            source_grid = self.E_bins,
            source_values = self.low
        )
        _, neutrino_luminosity_integrand_up = get_interpolated_segments(
            target_grid = am3_egrid_neutrinos,
            source_grid = self.E_bins,
            source_values = self.up
        )
        return am3_neutrino_grid_indices, neutrino_luminosity_integrand_low, neutrino_luminosity_integrand_up

def test_convert_neutrino_observation(result_am3, source_name):
    # larger redshift to make sure the transformation is correct
    REDSHIFT = 0.003355 * 1e5
    am3_egrid_neutrinos = result_am3.get_egrid_neutrinos()

    energy_conversion, spectrum_conversion, _ = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=REDSHIFT,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame"
    )

    NGC_1068_am3_neutrino_grid_indices, NGC_1068_neutrino_luminosity_integrand_low, NGC_1068_neutrino_luminosity_integrand_up = ConvertNeutrinoObservation(
        source_name = source_name,
        redshift = REDSHIFT,
    ).interpolate_on_am3_egrid_neutrinos(am3_egrid_neutrinos)

    plt.scatter(
        am3_egrid_neutrinos[NGC_1068_am3_neutrino_grid_indices] * energy_conversion,
        NGC_1068_neutrino_luminosity_integrand_low * (am3_egrid_neutrinos[NGC_1068_am3_neutrino_grid_indices] * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion,
        label="lower limit interpolated on am3 neutrino egrid",
    )
    plt.scatter(
        am3_egrid_neutrinos[NGC_1068_am3_neutrino_grid_indices] * energy_conversion,
        NGC_1068_neutrino_luminosity_integrand_up * (am3_egrid_neutrinos[NGC_1068_am3_neutrino_grid_indices] * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion,
        label="upper limit interpolated on am3 neutrino egrid",
    )
    plot_neutrino_flux(source_name)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E$ [eV]")
    plt.ylabel(r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=13, frameon=1, ncols=3)

    plt.show()

def get_nearest_indices_on_target_array(target_array, source_array):
    idx = np.searchsorted(target_array, source_array, side="left")
    idx = np.clip(idx, 1, len(target_array) - 1)

    left = target_array[idx - 1]
    right = target_array[idx]
    mask = (source_array - left) < (right - source_array)

    active_indices = np.where(mask, idx - 1, idx)
    return active_indices

class ConvertPhotonObservation():
    def __init__(self, source_name, catalog_name, redshift, xray_flux_upper_limit_multiplier, remove_4FGL_DR2_leftmost_point):
        self._load_and_convert_unit(source_name, catalog_name, xray_flux_upper_limit_multiplier, remove_4FGL_DR2_leftmost_point)
        self._observer_frame_flux2comoving_frame_luminosity_integrand(redshift)

    def _load_and_convert_unit(self, source_name, catalog_name, xray_flux_upper_limit_multiplier, remove_4FGL_DR2_leftmost_point):
        if source_name == "NGC_1068":
            if catalog_name == "4FGL-DR2":
                (Efgl_E_bins,
                Efgl_flux,
                Efgl_xerr_low,
                Efgl_xerr_up,
                Efgl_yerr_low,
                Efgl_yerr_up,
                Efgl_UL_flag) = np.genfromtxt("data/ps_data_release/resources/Fig4_SED/gammaray_0.1_to_100_GeV.txt", skip_header=True).T

                self.E_bins = Efgl_E_bins
                self.up = Efgl_flux + Efgl_yerr_up

                # remove the leftmost point because it's the bottleneck
                if remove_4FGL_DR2_leftmost_point:
                    self.E_bins = self.E_bins[1:]
                    self.up = self.up[1:]

                self.E_bins *= u.GeV.to(u.eV)
                self.up *= u.TeV.to(u.eV)

            elif catalog_name == "MAGIC":
                (magic_E_bins,
                magic_flux,
                magic_err_low,
                magic_err_up,
                magic_UL_flag) = np.genfromtxt("data/ps_data_release/resources/Fig4_SED/gammaray_above_200_GeV.txt", skip_header=True).T
    
                self.E_bins = magic_E_bins * u.GeV.to(u.eV)
                self.up = magic_flux * u.TeV.to(u.eV)
            else:
                mmdc_data = pd.read_csv("data/NGC1068_April062008_July102018.csv")
                catalog_name_data = mmdc_data[mmdc_data["catalog"] == catalog_name]

                self.E_bins = np.array(catalog_name_data["frequency"]) * u.Hz.to(u.eV, equivalencies=u.spectral())
                self.up = np.array(catalog_name_data["flux"] + catalog_name_data["flux_err"]) * u.erg.to(u.eV)
                # NGC 1068 is a type 2 AGN, where there's a torus in the line of sight absorbing X-ray but not gamma-ray. AM3 only simulates the corona region
                self.up *= xray_flux_upper_limit_multiplier

        elif source_name == "TXS_0506p056":
            mmdc_data = pd.read_csv("data/TXS0506+056_April062008_July102018.csv")
            catalog_name_data = mmdc_data[mmdc_data["catalog"] == catalog_name]

            self.E_bins = np.array(catalog_name_data["frequency"]) * u.Hz.to(u.eV, equivalencies=u.spectral())
            # TXS 0506+056 is a type 1 AGN, where there isn't a torus in the line of sight
            self.up = np.array(catalog_name_data["flux"] + catalog_name_data["flux_err"]) * u.erg.to(u.eV)

        elif source_name == "NGC_4151" and catalog_name == "Fermi_LAT":
            df = pd.read_csv(f"./data/{source_name}_gamma.csv")

            self.E_bins = np.array(df["Energy [GeV]"]) * u.GeV.to(u.eV)
            self.up = np.array(df["95% Flux UL [10^-7 MeV cm^-2 s^-1]"]) * 1e-7 * u.MeV.to(u.eV)

        elif source_name == "CGCG_420m015" and catalog_name == "Fermi_LAT":
            df = pd.read_csv(f"./data/{source_name}_gamma.csv")

            self.E_bins = np.array(df["Energy [GeV]"]) * u.GeV.to(u.eV)
            self.up = np.array(df["95% Flux UL [GeV cm^-2 s^-1]"]) * u.GeV.to(u.eV)

        elif source_name == "Circinus_Galaxy" and catalog_name == "Fermi_LAT":
            df = pd.read_csv(f"./data/{source_name}_gamma.csv")

            self.E_bins = np.array(df["Energy [GeV]"]) * u.GeV.to(u.eV)
            self.up = np.where(
                df["flag"] == "UL",
                df["95% Flux UL [10^-7 MeV cm^-2 s^-1]"],
                df["Flux [10^-7 MeV cm^-2 s^-1]"] + df["1 sigma Flux Error[10^-7 MeV cm^-2 s^-1]"]
            ) * 1e-7 * u.MeV.to(u.eV)

        elif source_name == "NGC_7469" and catalog_name == "Fermi_LAT":
            df = pd.read_csv(f"./data/{source_name}_gamma.csv")

            self.E_bins = np.array(df["Energy [GeV]"]) * u.GeV.to(u.eV)
            self.up = np.array(df["95% Flux UL [10^-8 MeV cm^-2 s^-1]"]) * 1e-8 * u.MeV.to(u.eV)

        else:
            raise ValueError(
                f"Invalid source name '{source_name}' provided."
                "Expected one of: 'NGC_1068', 'TXS_0506p056', 'NGC_4151', 'CGCG_420m015', 'Circinus_Galaxy', 'NGC_7469'."
            )

    def _observer_frame_flux2comoving_frame_luminosity_integrand(self, redshift):
        energy_conversion, spectrum_conversion, ebl_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
            redshift=redshift,
            energy_grid=self.E_bins,
            energy_grid_in="observer_frame"
        )

        self.photon_luminosity_integrand_up = self.up / (self.E_bins * spectrum_conversion * ebl_absorption)
        # do energy grid at the end!
        self.E_bins /= energy_conversion

    def get_nearest_indices_on_am3_egrid_photons(self, am3_egrid_photons):
        am3_photon_grid_indices = get_nearest_indices_on_target_array(
            target_array = am3_egrid_photons,
            source_array = self.E_bins
        )
        return am3_photon_grid_indices, self.photon_luminosity_integrand_up

def convert_photon_observation_multiple_catalog_name(source_name, catalog_name_list, redshift, xray_flux_upper_limit_multiplier, remove_4FGL_DR2_leftmost_point, am3_egrid_photons):
    mappings = [
        ConvertPhotonObservation(
            source_name,
            catalog_name,
            redshift,
            xray_flux_upper_limit_multiplier,
            remove_4FGL_DR2_leftmost_point
        ).get_nearest_indices_on_am3_egrid_photons(am3_egrid_photons)
        for catalog_name in catalog_name_list
    ]

    source_name_am3_photon_grid_indices = np.concatenate([mapping[0] for mapping in mappings])
    source_name_photon_luminosity_integrand_up = np.concatenate([mapping[1] for mapping in mappings])

    return source_name_am3_photon_grid_indices, source_name_photon_luminosity_integrand_up

def test_convert_photon_observation(result_am3, source_name, catalog_name_list):
    # larger redshift to make sure the transformation is correct,
    # but when redshift is too big ebl_absorption will be too big,
    # and self.photon_luminosity_integrand_up reaches float number lower limit,
    # causing the error to be too big
    REDSHIFT = 0.003355
    am3_egrid_photons = result_am3.get_egrid_photons()

    energy_conversion, spectrum_conversion, ebl_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=REDSHIFT,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame"
    )

    NGC_1068_am3_photon_grid_indices, NGC_1068_photon_luminosity_integrand_up = convert_photon_observation_multiple_catalog_name(
        source_name = source_name,
        catalog_name_list = catalog_name_list,
        redshift = REDSHIFT,
        xray_flux_upper_limit_multiplier = 10.0,
        remove_4FGL_DR2_leftmost_point = True,
        am3_egrid_photons = am3_egrid_photons
    )

    plt.scatter(
        am3_egrid_photons[NGC_1068_am3_photon_grid_indices] * energy_conversion,
        NGC_1068_photon_luminosity_integrand_up * (am3_egrid_photons[NGC_1068_am3_photon_grid_indices] * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption[NGC_1068_am3_photon_grid_indices],
        label="upper limit on am3 photon egrid",
        c="k"
    )
    plot_photon_flux(source_name)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E$ [eV]")
    plt.ylabel(r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]")
    plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.1), fontsize=13, frameon=1, ncols=3)
    plt.axis([1e2,1e14,1e-14,1e-9])

    plt.show()