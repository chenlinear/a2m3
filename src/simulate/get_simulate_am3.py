import numpy as np
import matplotlib.pyplot as plt
import astropy.constants as const

from am3 import AM3

from .injection_rate import powerlaw, maxwell_juttner_electron, planck_photon, QSOInjectionRate

def sphere_volume(radius):
    return 4.0 / 3.0 * np.pi * radius**3

def get_am3(had_optimizer=True):
    am3 = AM3()

    # https://gitlab.desy.de/am3/am3/-/blob/master/libpython/python_interface.cc
    am3.set_lep_optimizer_on()
    if had_optimizer:
        am3.set_had_optimizer_on()
    am3.update_energy_grid(1e-6, 1e3, 1e18)
    am3.set_profile_timing(0)# profile timing of each process, default 1
    # am3.set_process_expansion(0); am3.set_process_adiabatic_cooling(0)# the size of the corona is steady
    # am3.set_process_quantum_syn(0)# magnetic field << 10^13 G

    am3.init_kernels()

    return am3

def simulate_am3(
    am3,
    mag_field,# Guass
    escape_timescale,# s
    pp_target_proton_density,# 1/cm^3
    proton_injection_rate,# am3.set_injection_rate_protons $E dN/(dE dt dV)$. 1/(cm^3 s).
    electron_injection_rate,# am3.set_injection_rate_electrons $E dN/(dE dt dV)$. 1/(cm^3 s).
    photon_injection_rate,# am3.set_injection_rate_photons $E dN/(dE dt dV)$. 1/(cm^3 s).
    solver_time_step_interval=1e-1,# t_esc
    evolve=True
):
    am3.set_mag_field(mag_field)
    am3.set_escape_timescale(escape_timescale)
    am3.set_solver_time_step(solver_time_step_interval * am3.get_escape_timescale())
    am3.set_pp_target_proton_density(pp_target_proton_density)

    am3.clear_particle_densities()
    am3.set_injection_rate_protons(proton_injection_rate)
    am3.set_injection_rate_electrons(electron_injection_rate)
    am3.set_injection_rate_photons(photon_injection_rate)

    if evolve:
        time = 0.0
        # the while loop runs the simulation (1 + solver_time_step_interval) * escape_timescale
        while time < am3.get_escape_timescale():
            am3.evolve_step()
            time += am3.get_solver_time_step()

    return am3

def simulate_am3_powerlaw_proton_powerlaw_photon(
    am3,
    mag_field,# Guass
    radius,# cm
    pp_target_proton_density,# 1/cm^3
    proton_injection_luminosity,# erg/s
    proton_cutoff,
    proton_min_energy,# eV
    proton_max_energy_min_energy_ratio,# eV
    proton_spectral_index,
    photon_injection_luminosity,# erg/s
    photon_cutoff,
    photon_min_energy,# eV
    photon_max_energy_min_energy_ratio,# eV
    photon_spectral_index
):
    escape_timescale = radius / const.c.cgs.value
    volume = sphere_volume(radius)

    proton_injection_rate = powerlaw(
        energy_grid=am3.get_egrid_had(),
        volume=volume,
        injection_luminosity=proton_injection_luminosity,
        cutoff=proton_cutoff,
        min_energy=proton_min_energy,
        max_energy_min_energy_ratio=proton_max_energy_min_energy_ratio,
        spectral_index=proton_spectral_index
    )
    electron_injection_rate = np.zeros_like(am3.get_egrid_lep())
    photon_injection_rate = powerlaw(
        energy_grid=am3.get_egrid_photons(),
        volume=volume,
        injection_luminosity=photon_injection_luminosity,
        cutoff=photon_cutoff,
        min_energy=photon_min_energy,
        max_energy_min_energy_ratio=photon_max_energy_min_energy_ratio,
        spectral_index=photon_spectral_index
    )

    am3 = simulate_am3(
        am3=am3,
        mag_field=mag_field,
        escape_timescale=escape_timescale,
        pp_target_proton_density=pp_target_proton_density,
        proton_injection_rate=proton_injection_rate,
        electron_injection_rate=electron_injection_rate,
        photon_injection_rate=photon_injection_rate
    )

    return am3

def simulate_am3_powerlaw_proton_maxwell_juttner_electron_planck_photon(
    am3,
    mag_field,# Guass
    radius,# cm
    pp_target_proton_density,# 1/cm^3
    proton_injection_luminosity,# erg/s
    proton_cutoff,
    proton_min_energy,# eV
    proton_max_energy_min_energy_ratio,# eV
    proton_spectral_index,
    electron_injection_luminosity,# erg/s
    electron_temperature,# eV
    photon_injection_luminosity,# erg/s
    photon_temperature,# eV
    **simulate_am3_kwargs
):
    escape_timescale = radius / const.c.cgs.value
    volume = sphere_volume(radius)

    proton_injection_rate = powerlaw(
        energy_grid=am3.get_egrid_had(),
        volume=volume,
        injection_luminosity=proton_injection_luminosity,
        cutoff=proton_cutoff,
        min_energy=proton_min_energy,
        max_energy_min_energy_ratio=proton_max_energy_min_energy_ratio,
        spectral_index=proton_spectral_index
    )
    electron_injection_rate = maxwell_juttner_electron(
        energy_grid=am3.get_egrid_lep(),
        volume=volume,
        injection_luminosity=electron_injection_luminosity,
        temperature=electron_temperature
    )
    photon_injection_rate = planck_photon(
        energy_grid=am3.get_egrid_photons(),
        volume=volume,
        injection_luminosity=photon_injection_luminosity,
        temperature=photon_temperature
    )

    am3 = simulate_am3(
        am3=am3,
        mag_field=mag_field,
        escape_timescale=escape_timescale,
        pp_target_proton_density=pp_target_proton_density,
        proton_injection_rate=proton_injection_rate,
        electron_injection_rate=electron_injection_rate,
        photon_injection_rate=photon_injection_rate,
        **simulate_am3_kwargs
    )

    return am3

def simulate_am3_powerlaw_proton_qso_photon(
    am3,
    mag_field,# Guass
    corona_relative_radius,# $R / R_g$
    pp_target_proton_density,# 1/cm^3
    proton_injection_luminosity,# erg/s
    proton_cutoff,
    proton_min_energy,# eV
    proton_max_energy_min_energy_ratio,# eV
    proton_spectral_index,
    black_hole_mass,# const.M_sun
    mass_accretion_rate,# $L / L_{Edd}$
    warm_region_radius_radius_ratio,
):
    gravitational_radius = (const.G * (black_hole_mass * const.M_sun) / const.c**2).cgs.value
    radius = corona_relative_radius * gravitational_radius

    escape_timescale = radius / const.c.cgs.value
    volume = sphere_volume(radius)

    proton_injection_rate = powerlaw(
        energy_grid=am3.get_egrid_had(),
        volume=volume,
        injection_luminosity=proton_injection_luminosity,
        cutoff=proton_cutoff,
        min_energy=proton_min_energy,
        max_energy_min_energy_ratio=proton_max_energy_min_energy_ratio,
        spectral_index=proton_spectral_index
    )
    electron_injection_rate = np.zeros_like(am3.get_egrid_lep())
    photon_injection_rate = QSOInjectionRate(
        black_hole_mass=black_hole_mass,
        mass_accretion_rate=mass_accretion_rate,
        corona_relative_radius=corona_relative_radius,
        warm_region_radius_radius_ratio=warm_region_radius_radius_ratio,
        energy_grid=am3.get_egrid_photons(),
        volume=volume
    ).get_injection_rate()

    am3 = simulate_am3(
        am3=am3,
        mag_field=mag_field,
        escape_timescale=escape_timescale,
        pp_target_proton_density=pp_target_proton_density,
        proton_injection_rate=proton_injection_rate,
        electron_injection_rate=electron_injection_rate,
        photon_injection_rate=photon_injection_rate
    )

    return am3

def test_get_simulate_am3():
    # if this function crashes the kernel, re-run the code. It's a problem of am3.
    MAG_FIELD = 1e3
    RADIUS = 10 * 3.9e12
    PP_TARGET_PROTON_DENSITY = 1e8
    PROTON_INJECTION_LUMINOSITY = 7.7e42
    PROTON_CUTOFF = "right_side_exponential_cutoff"
    PROTON_MIN_ENERGY = 30e12
    PROTON_MAX_ENERGY_MIN_ENERGY_RATIO = 1e1
    PROTON_SPECTRAL_INDEX = 3.2
    PHOTON_INJECTION_LUMINOSITY = 2.2e43
    PHOTON_CUTOFF = "right_side_exponential_cutoff"
    PHOTON_MIN_ENERGY = 0.3e3
    PHOTON_MAX_ENERGY_MIN_ENERGY_RATIO = 1e1
    PHOTON_SPECTRAL_INDEX = 2.4

    def test_get_simulate_am3_part1():
        am3 = get_am3()

        for _ in range(100):# run certain times
            result_am3_1 = simulate_am3_powerlaw_proton_powerlaw_photon(
                am3=am3,
                mag_field=MAG_FIELD * np.random.rand(),
                radius=RADIUS * np.random.rand(),
                pp_target_proton_density=PP_TARGET_PROTON_DENSITY * np.random.rand(),
                proton_injection_luminosity=PROTON_INJECTION_LUMINOSITY * np.random.rand(),
                proton_cutoff=PROTON_CUTOFF,
                proton_min_energy=PROTON_MIN_ENERGY * np.random.rand(),
                proton_max_energy_min_energy_ratio=PROTON_MAX_ENERGY_MIN_ENERGY_RATIO * np.random.rand(),
                proton_spectral_index=PROTON_SPECTRAL_INDEX * np.random.rand(),
                photon_injection_luminosity=PHOTON_INJECTION_LUMINOSITY * np.random.rand(),
                photon_cutoff=PHOTON_CUTOFF,
                photon_min_energy=PHOTON_MIN_ENERGY * np.random.rand(),
                photon_max_energy_min_energy_ratio=PHOTON_MAX_ENERGY_MIN_ENERGY_RATIO * np.random.rand(),
                photon_spectral_index=PHOTON_SPECTRAL_INDEX * np.random.rand()
            )

        result_am3_2 = simulate_am3_powerlaw_proton_powerlaw_photon(
            am3=am3,
            mag_field=MAG_FIELD * 0.1,# times 0.1 to make sure the simulation does not crash when parameters go down
            radius=RADIUS * 0.1,
            pp_target_proton_density=PP_TARGET_PROTON_DENSITY * 0.1,
            proton_injection_luminosity=PROTON_INJECTION_LUMINOSITY * 0.1,
            proton_cutoff=PROTON_CUTOFF,
            proton_min_energy=PROTON_MIN_ENERGY * 0.1,
            proton_max_energy_min_energy_ratio=PROTON_MAX_ENERGY_MIN_ENERGY_RATIO * 0.1,
            proton_spectral_index=PROTON_SPECTRAL_INDEX * 0.1,
            photon_injection_luminosity=PHOTON_INJECTION_LUMINOSITY * 0.1,
            photon_cutoff=PHOTON_CUTOFF,
            photon_min_energy=PHOTON_MIN_ENERGY * 0.1,
            photon_max_energy_min_energy_ratio=PHOTON_MAX_ENERGY_MIN_ENERGY_RATIO * 0.1,
            photon_spectral_index=PHOTON_SPECTRAL_INDEX * 0.1
        )

        return result_am3_2.get_photons()

    def test_get_simulate_am3_part2():
        am3 = get_am3()
        result_am3_2 = simulate_am3_powerlaw_proton_powerlaw_photon(
            am3=am3,
            mag_field=MAG_FIELD * 0.1,
            radius=RADIUS * 0.1,
            pp_target_proton_density=PP_TARGET_PROTON_DENSITY * 0.1,
            proton_injection_luminosity=PROTON_INJECTION_LUMINOSITY * 0.1,
            proton_cutoff=PROTON_CUTOFF,
            proton_min_energy=PROTON_MIN_ENERGY * 0.1,
            proton_max_energy_min_energy_ratio=PROTON_MAX_ENERGY_MIN_ENERGY_RATIO * 0.1,
            proton_spectral_index=PROTON_SPECTRAL_INDEX * 0.1,
            photon_injection_luminosity=PHOTON_INJECTION_LUMINOSITY * 0.1,
            photon_cutoff=PHOTON_CUTOFF,
            photon_min_energy=PHOTON_MIN_ENERGY * 0.1,
            photon_max_energy_min_energy_ratio=PHOTON_MAX_ENERGY_MIN_ENERGY_RATIO * 0.1,
            photon_spectral_index=PHOTON_SPECTRAL_INDEX * 0.1
        )
        return result_am3_2.get_photons()

    test_get_simulate_am3_part1_result = test_get_simulate_am3_part1()
    test_get_simulate_am3_part2_result = test_get_simulate_am3_part2()
    plt.plot(test_get_simulate_am3_part1_result, label="test_get_simulate_am3_part1_result")
    plt.plot(test_get_simulate_am3_part2_result, label="test_get_simulate_am3_part2_result")
    plt.xscale("log")
    plt.yscale("log")
    plt.legend()
    plt.axis([1e0,5e2,1e-7,1e15])
    plt.show()

    print(
        "simulate_am3() can be reused because it cleans the previous result,\n", 
        "so these values are indistinguishable in flux plots: \n",
        np.log10(test_get_simulate_am3_part2_result) - np.log10(test_get_simulate_am3_part1_result)
    )