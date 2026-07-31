import time

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import kn
import astropy.units as u
import astropy.constants as const

from am3 import AM3

# we use https://github.com/JohannesBuchner/pyAGNSED/tree/c279842
from .pyAGNSED.src.qsosed import qsosed

# we don't use https://github.com/arnauqb/qsosed/, because it's slower
from .qsosed.sed import SED
from .qsosed.am3sed import AM3SED

ELECTRON_MASS_EV = (const.m_e * const.c**2).to(u.eV).value

def normalize(injection_rate_integrand, gamma_grid, volume, injection_luminosity):
    r"""
    Assume uniform distribution in time and space $E dN/(dE dt dV) = a f(\gamma)$,
    we have $L/V = \int E dN/(dE dt dV) dE = \int a f(\gamma) d(m_e c^2 \gamma)$.
    Note both sides have unit eV/(cm^3 s).
    Thus we have $a = L/(V m_e c^2 \int f(\gamma) d\gamma)$ with unit 1/(cm^3 s).

    Args:
        injection_rate_integrand (am3.set_injection_rate_<particle>()): $f(\gamma)$. unitless.
        gamma_grid (am3.get_egrid_<grid_type>() / ELECTRON_MASS_EV): unitless.
        volume (float): cm^3.
        injection_luminosity (float): erg/s.

    Returns:
        injection_rate (am3.set_injection_rate_<particle>()): $E dN/(dE dt dV) = a f(\gamma)$. 1/(cm^3 s).
    """
    injection_rate_integral = np.trapezoid(injection_rate_integrand, gamma_grid)# unitless
    injection_luminosity *= u.erg.to(u.eV)# erg/s -> eV/s
    normalization = injection_luminosity / volume / ELECTRON_MASS_EV / injection_rate_integral# 1/(cm^3 s)

    injection_rate = normalization * injection_rate_integrand# 1/(cm^3 s)
    return injection_rate

def powerlaw(energy_grid, volume, injection_luminosity, cutoff, min_energy, max_energy_min_energy_ratio, spectral_index):
    r"""
    Args:
        energy_grid (am3.get_egrid_<grid_type>()): eV.
        volume (float): cm^3.
        injection_luminosity (float): erg/s.
        cutoff (str): 'simple', 'right_side_exponential_cutoff', 'both_sides_exponential_cutoff'.
        min_energy (float): eV.
        max_energy_min_energy_ratio (float)
        spectral_index (float): defined to be $\alpha$ in $dN/(dE dt dV) = a \gamma^{-\alpha}$.

    Returns:
        injection_rate (am3.set_injection_rate_<particle>()): $E dN/(dE dt dV) = a f(\gamma) = a \gamma^{-\alpha + 1}$. 1/(cm^3 s).
    """
    gamma_grid = energy_grid / ELECTRON_MASS_EV
    min_gamma = min_energy / ELECTRON_MASS_EV
    max_gamma = min_energy * max_energy_min_energy_ratio / ELECTRON_MASS_EV

    # $f(\gamma) = \gamma^{-\alpha+1}$
    if cutoff == "simple":
        injection_rate_integrand = (
            gamma_grid ** (-spectral_index + 1.0)
            * (gamma_grid >= min_gamma)
            * (gamma_grid <= max_gamma)
        )
    # $f(\gamma) = \gamma^{-\alpha+1} \exp{- \gamma / \gamma_max}$
    # the same as `am3.set_powerlaw_injection_parameters_<particle>()`
    # with `min energy` = `break energy`, `spectral index below the break` = `spectral index above the break`,
    # and exponential cutoff steepness $\beta = 1.0$ in $dN/dE = a (\gamma / \gamma_{mid})^{-\alpha} \exp{- (E / E_{max})^{\beta}}$
    # see https://gitlab.desy.de/am3/am3/-/blob/master/src/Injection.cc
    elif cutoff == "right_side_exponential_cutoff":
        injection_rate_integrand = (
            gamma_grid ** (-spectral_index + 1.0)
            * (gamma_grid >= min_gamma)
            * np.exp(-gamma_grid / max_gamma)
        )
    # $f(\gamma) = \gamma^{-\alpha+1} \exp{- \gamma_min / \gamma} \exp{- \gamma / \gamma_max}$
    elif cutoff == "both_sides_exponential_cutoff":
        injection_rate_integrand = (
            gamma_grid ** (-spectral_index + 1.0)
            * np.exp(-min_gamma / gamma_grid)
            * np.exp(-gamma_grid / max_gamma)
        )
    else:
        raise ValueError(f"Invalid cutoff '{cutoff}' provided. Expected one of: 'simple', 'right_side_exponential_cutoff', 'both_sides_exponential_cutoff'.")

    injection_rate = normalize(injection_rate_integrand, gamma_grid, volume, injection_luminosity)
    return injection_rate

def maxwell_juttner_electron(energy_grid, volume, injection_luminosity, temperature):
    r"""
    In https://arxiv.org/abs/1706.05227,
    eq (4a) is $dN/d\gamma$, so we multiply it by $\gamma$ to get $\gamma dN/d\gamma$.

    Args:
        energy_grid (am3.get_egrid_lep()): eV.
        volume (float): cm^3.
        injection_luminosity (float): erg/s.
        temperature (float): eV.

    Returns:
        injection_rate (am3.set_injection_rate_electrons()): $E dN/(dE dt dV)$. 1/(cm^3 s).
    """
    theta = temperature / ELECTRON_MASS_EV
    gamma_grid = energy_grid / ELECTRON_MASS_EV
    gamma_grid[0] = 1.0# am3.get_egrid_lep() starts with rest energy, so we correct this to be exact 1.0
    beta_grid = np.sqrt(1.0 - 1.0 / np.square(gamma_grid))
    injection_rate_integrand = gamma_grid**3 * beta_grid / theta / kn(2, 1.0 / theta) * np.exp(-gamma_grid / theta)

    injection_rate = normalize(injection_rate_integrand, gamma_grid, volume, injection_luminosity)
    return injection_rate

def planck_photon(energy_grid, volume, injection_luminosity, temperature):
    r"""
    In DM 2009 - High Energy Radiation from Black Holes,
    eq 5.16 is $dN/(dVd\epsilon)$, so we multiply it by $\epsilon$ to get $\epsilon dN/(dVd\epsilon)$.
    It has unit 1/(cm3), so we multiply it by volume to get a unitless quantity.
    Luminosity essentially determines the effective volume of blackbody radiation.

    Args:
        energy_grid (am3.get_egrid_photons()): eV.
        volume (float): cm^3.
        injection_luminosity (float): erg/s.
        temperature (float): eV.

    Returns:
        injection_rate (am3.set_injection_rate_photons()): $E dN/(dE dt dV)$. 1/(cm^3 s).
    """
    ELECTRON_COMPTON_WAVELENGTH = (const.h / const.m_e / const.c).cgs.value
    epsilon_grid = energy_grid / ELECTRON_MASS_EV
    injection_rate_integrand = 8.0 * np.pi / ELECTRON_COMPTON_WAVELENGTH**3 * epsilon_grid**3 / np.expm1(energy_grid / temperature) * volume

    injection_rate = normalize(injection_rate_integrand, epsilon_grid, volume, injection_luminosity)
    return injection_rate

class QSOInjectionRate(qsosed):
    def __init__(self, black_hole_mass, mass_accretion_rate, corona_relative_radius, warm_region_radius_corona_radius_ratio, energy_grid, volume):
        """
        Args:
            black_hole_mass (float): const.M_sun
            mass_accretion_rate (float): $L / L_{Edd}$
            corona_relative_radius (float): $R / R_g$
            warm_region_radius_corona_radius_ratio (float): $r_warm / r_hot$ in the original paper
            energy_grid (am3.get_egrid_photons()): eV.
            volume (float): cm^3
        """

        #Read params
        self.M = black_hole_mass
        dist = 0.0
        self.D, self.d = dist, (dist * u.Mpc).to(u.cm).value
        self.mdot = mass_accretion_rate
        self.a = 0.0
        self.cosinc = 0.5
        self.inc = np.arccos(self.cosinc)
        self.fcol = 1.0
        self.z = 0.0

        #Fixed pars
        self.kTe_h = 100 #keV
        self.kTe_w = 0.2 #keV
        self.gamma_w = 2.5

        #initiating constants
        self._set_constants()

        #Performing checks
        self._check_spin()
        self._check_inc()

        #Calculating disc params 
        self._calc_risco()
        self._calc_r_selfGravity()
        self._calc_Ledd()
        self._calc_efficiency()

        #physical conversion factors
        self.Mdot_edd = self.L_edd/(self.eta * self.c**2)
        self.Rg = (self.G * self.M)/(self.c**2)

        #Calculating disc regions
        self.r_h = corona_relative_radius
        self.r_w = warm_region_radius_corona_radius_ratio*self.r_h
        self.r_out = self.r_sg
        self.hmax = min(100.0, self.r_h)

        if self.r_w > self.r_sg:
            self.r_w = self.r_sg


        #Energy/frequency grid
        self.Egrid = energy_grid * u.eV.to(u.keV)
        self.nu_grid = (self.Egrid * u.keV).to(u.Hz,
                                equivalencies=u.spectral()).value
        self.wave_grid = (self.Egrid * u.keV).to(u.AA,
                                equivalencies=u.spectral()).value

        self.E_obs = self.Egrid/(1+self.z)
        self.nu_obs = self.nu_grid/(1+self.z)
        self.wave_obs = self.wave_grid * (1+self.z)

        #Creating radal grid over disc and warm compton regions
        #using spacing of dr_dex
        self.dlog_r = 1/self.dr_dex
        self.logr_ad_bins = self._make_rbins(np.log10(self.r_w), np.log10(self.r_out))
        self.logr_wc_bins = self._make_rbins(np.log10(self.r_h), np.log10(self.r_w))
        self.logr_hc_bins = self._make_rbins(np.log10(self.risco), np.log10(self.r_h))


        #Setting X-ray power
        self._calc_Ldiss()
        self._calc_Lseed()
        self.rep = True
        self.Lx = self.Ldiss + self.Lseed

        self._set_gammah()

        self.volume = volume

    def get_injection_rate(self):
        r"""
        Returns:
            injection_rate (am3.set_injection_rate_photons()): $E dN/(dE dt dV)$. 1/(cm^3 s).
        """
        self.set_units("counts")
        injection_rate = self.Egrid * self.get_SED() / self.volume
        return injection_rate

def OUV_X_ray():
    r"""
    https://arxiv.org/abs/1904.04226
    disk OUV, corona X-ray and proton density $n_p$ are a function of $L_X$ and $M$
    """
    pass

def test_powerlaw_injection_rate():
    PROTON_LUMINOSITY = 7.7e42
    PROTON_MIN_ENERGY = 30e12
    PROTON_MAX_ENERGY_MIN_ENERGY_RATIO = 1e1
    PROTON_SPECTRAL_INDEX = 3.2
    ESCAPE_TIMESCALE = 1e3# s

    am3_1 = AM3()
    am3_1.init_kernels()
    am3_1.set_escape_timescale(ESCAPE_TIMESCALE)
    volume_1 = 4.0 / 3.0 * np.pi * (am3_1.get_escape_timescale() * const.c.cgs.value)**3

    proton_injection_rate = powerlaw(
        energy_grid = am3_1.get_egrid_had(),
        volume = volume_1,
        injection_luminosity = PROTON_LUMINOSITY,
        cutoff = "right_side_exponential_cutoff",
        min_energy = PROTON_MIN_ENERGY,
        max_energy_min_energy_ratio = PROTON_MAX_ENERGY_MIN_ENERGY_RATIO,
        spectral_index = PROTON_SPECTRAL_INDEX
    )
    am3_1.clear_particle_densities()
    am3_1.set_injection_rate_protons(proton_injection_rate)

    am3_2 = AM3()
    am3_2.init_kernels()
    am3_2.set_escape_timescale(ESCAPE_TIMESCALE)
    volume_2 = 4.0 / 3.0 * np.pi * (am3_2.get_escape_timescale() * const.c.cgs.value)**3

    am3_2.clear_particle_densities()
    am3_2.set_powerlaw_injection_parameters_protons(
        volume_2,
        PROTON_LUMINOSITY,
        PROTON_MIN_ENERGY,
        PROTON_MIN_ENERGY,
        PROTON_MIN_ENERGY * PROTON_MAX_ENERGY_MIN_ENERGY_RATIO,
        PROTON_SPECTRAL_INDEX,
        PROTON_SPECTRAL_INDEX,
        1.0
    )

    plt.plot(am3_1.get_egrid_had(), am3_1.get_injection_rate_protons(), label="my proton powerlaw")
    plt.plot(am3_2.get_egrid_had(), am3_2.get_injection_rate_protons(), label="am3 proton powerlaw")
    plt.xscale("log")
    plt.yscale("log")
    plt.legend()
    plt.axis([1e13,2e16,1e-20,1e1])
    plt.show()

    print(
        "powerlaw injection function is indistinguishable from the one in am3,\n", 
        "so these values are indistinguishable in flux plots: \n",
        np.log10(am3_2.get_injection_rate_protons()) - np.log10(am3_1.get_injection_rate_protons())
    )

def test_qsosed():
    # in the precision of our problem, the two models are the same.
    # pyAGNSED
    start_time = time.perf_counter()
    qso = qsosed(M=1e8, dist=100, log_mdot=np.log(0.5), a=0.1, cos_inc=1.0, fcol=1)
    qso.set_units("counts")
    pyAGNSED_spectrum = qso.get_SED(as_flux=True)
    end_time = time.perf_counter()
    print(f"pyAGNSED runtime: {end_time - start_time:.6f} s")

    energy_grid = qso.Egrid
    plt.loglog(energy_grid, energy_grid**2 * pyAGNSED_spectrum, label="pyAGNSED")

    # qsosed
    energy_grid = np.geomspace(1e-4, 200.0, 1000)
    qsosed_spectrum = SED(spin=0.1, reprocessing=True).total_flux(distance=100 * u.Mpc.to(u.cm))
    plt.loglog(
        energy_grid,
        energy_grid * qsosed_spectrum,
        label="qsosed"
    )

    # qsosed for AM3
    am3 = AM3()
    am3.update_energy_grid(1e-6, 1e3, 1e18)
    am3.init_kernels()

    start_time = time.perf_counter()
    qsosed_for_am3_spectrum = AM3SED(spin=0.1, reprocessing=True).total_flux(distance=100 * u.Mpc.to(u.cm))
    end_time = time.perf_counter()
    print(f"qsosed for AM3 runtime: {end_time - start_time:.6f} s")
    plt.loglog(
        am3.get_egrid_photons() * u.eV.to(u.keV),
        am3.get_egrid_photons() * qsosed_for_am3_spectrum / u.keV.to(u.eV),
        label="qsosed for AM3"
    )

    plt.xlabel(r"Energy $E$ [ keV ]")
    plt.ylabel(r"$E \, F_E$  [ keV$^2$ (Photons / cm$^{2}$ / s / keV)]")
    plt.legend()
    plt.axis([1e-4,1e2,1e-2,1e1])
    plt.show()