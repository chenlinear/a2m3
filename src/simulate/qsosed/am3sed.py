import numpy as np
import astropy.units as u

from .constants import Constants as const
from .sed import convert_units, SED

class AM3SED(SED):
    def __init__(
        self,
        M=1e8,
        mdot=0.5,
        spin=0,
        spin_sign=1,
        mu=1,
        reprocessing=False,
        hard_xray_fraction=0.02,
        corona_electron_energy=100,
        warm_electron_energy=0.2,
        warm_photon_index=2.5,
        reflection_albedo=0.3,
        number_bins_fractions=3000,
    ):
        self.ENERGY_MIN = convert_units(1.06144578823519e-06 * u.eV, u.keV)# keV
        self.ENERGY_MIN_ERG = convert_units(self.ENERGY_MIN * u.keV, u.erg)
        self.ENERGY_MAX = convert_units(1.1025103302053261e+18 * u.eV, u.keV)# keV
        self.ENERGY_MAX_ERG = convert_units(self.ENERGY_MAX * u.keV, u.erg)
        self.ENERGY_RANGE_NUM_BINS = 554
        self.ENERGY_BIN_EDGES_KEV = np.geomspace(
            self.ENERGY_MIN, self.ENERGY_MAX, self.ENERGY_RANGE_NUM_BINS + 1
        )
        self.ENERGY_BIN_WIDTHS_KEV = np.diff(self.ENERGY_BIN_EDGES_KEV)
        self.ENERGY_RANGE_KEV = (
            self.ENERGY_BIN_EDGES_KEV[:-1]
            + (self.ENERGY_BIN_EDGES_KEV[1:] - self.ENERGY_BIN_EDGES_KEV[:-1]) / 2.0
        )
        self.ENERGY_RANGE_ERG = convert_units(
            self.ENERGY_RANGE_KEV * u.keV, u.erg
        )  # np.geomspace(ENERGY_MIN_ERG, ENERGY_MAX_ERG, ENERGY_RANGE_NUM_BINS)
        self.ELECTRON_REST_MASS = 511.0  # kev
        self.ENERGY_UV_LOW_CUT_KEV = 0.00387
        self.ENERGY_UV_HIGH_CUT_KEV = 0.06
        self.ENERGY_XRAY_LOW_CUT_KEV = 0.1
        self.UV_MASK = (self.ENERGY_RANGE_KEV > self.ENERGY_UV_LOW_CUT_KEV) & (
            self.ENERGY_RANGE_KEV < self.ENERGY_UV_HIGH_CUT_KEV
        )

        # read parameters #
        self.M = M  # black hole mass in solar masses
        self.mdot = mdot  # mdot = Mdot / Mdot_Eddington
        self.spin = spin  # dimensionless black hole spin
        self.spin_sign = spin_sign  # +1 for prograde rotation, -1 for retrograde
        self.mu = mu

        # useful quantities #
        self.Rg = const.G * M * const.Ms / const.c**2  # gravitational radius
        self.number_bins_fractions = number_bins_fractions

        # model parameters
        self.hard_xray_fraction = (
            hard_xray_fraction  # fraction of energy in Eddington units in the corona.
        )
        self.corona_electron_energy = (
            corona_electron_energy  # temperature of the corona's electrons in keV.
        )
        self.warm_electron_energy = (
            warm_electron_energy  # temperature of the soft region's electrons in keV.
        )
        self.warm_photon_index = (
            warm_photon_index  # powerlaw index of the warm component.
        )
        self.reflection_albedo = (
            reflection_albedo  # reflection albedo for the reprocessed flux.
        )
        self.corona_radius = self.corona_find_radius
        self.corona_height = min(100.0, self.corona_radius)
        self.warm_radius = 2 * self.corona_radius  # 0.87 * 2 * self.corona_radius
        self.disc_alpha = 0.1

        # set reprocessing to false to compute corona luminosity
        self.reprocessing = False
        self.corona_luminosity = self.corona_compute_luminosity
        self.reprocessing = reprocessing  # set reprocessing to the desired value
        self.uv_fraction, self.xray_fraction = self.compute_uv_and_xray_fraction()
        try:
            assert reprocessing in [False, True]  #
        except:
            print(
                "Reprocessing has to be either False (no reprocessing) or True (include reprocessing)."
            )

    def get_injection_rate(self):
        # divide by volume, also note unit transformation
        pass

def print_energy_grid_information():
    import numpy as np
    from am3 import AM3
    
    am3 = AM3()
    am3.set_lep_optimizer_on()
    am3.set_had_optimizer_on()
    am3.update_energy_grid(1e-6, 1e3, 1e18)
    am3.init_kernels()
    
    EGRID_PHOTONS = am3.get_egrid_photons()
    ENERGY_MIN = EGRID_PHOTONS[0]
    print(ENERGY_MIN)
    ENERGY_MAX = EGRID_PHOTONS[-1]
    print(ENERGY_MAX)
    ENERGY_RANGE_NUM_BINS = am3.get_grid_size_photons() - 1
    print(ENERGY_RANGE_NUM_BINS)
    ENERGY_BIN_EDGES_KEV = np.geomspace(
        ENERGY_MIN, ENERGY_MAX, ENERGY_RANGE_NUM_BINS + 1
    )
    plt.plot(EGRID_PHOTONS)
    plt.plot(ENERGY_BIN_EDGES_KEV)
    plt.yscale("log")
    plt.show()
    print(np.log(EGRID_PHOTONS) - np.log(ENERGY_BIN_EDGES_KEV))