import itertools

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
from scipy.interpolate import interp1d
import astropy.units as u
import astropy.constants as const

from .utils.read_json import read_json
from .redshift_ebl import comoving_frame_luminosity_integrand2observer_frame_flux, comoving_frame_density2comoving_frame_luminostiy_integrand

def format_name(text):
    replacements = {
        "_": " ",
        "p": "+",
        "m": "-"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

def plot_comoving_frame_density(result_am3, source_name):
    fig, axs = plt.subplots(3, 1, figsize=(7, 13))
    fig.suptitle(format_name(source_name)+" (Comoving Frame)")

    r"""Primary Particle Densities"""
    ax1 = axs[0]
    plt.sca(ax1)

    plt.plot(
        result_am3.get_egrid_had(),
        (result_am3.get_injection_rate_protons() * result_am3.get_escape_timescale()) * result_am3.get_egrid_had() * u.eV.to(u.GeV),
        label=r"$\rm{p}$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_lep(),
        (result_am3.get_injection_rate_electrons() * result_am3.get_escape_timescale()) * result_am3.get_egrid_lep() * u.eV.to(u.GeV),
        label=r"$\rm{e}^-$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_photons(),
        (result_am3.get_injection_rate_photons() * result_am3.get_escape_timescale()) * result_am3.get_egrid_photons() * u.eV.to(u.GeV),
        label=r"$\gamma$",
        linewidth=3.0
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E^\prime$ [eV]")
    plt.ylabel(r"$E^{\prime2} dN/dE^\prime$ [GeV cm$^{-3}$]")
    plt.annotate("Primary Particle Densities", (0.01, 0.99), fontsize=15, horizontalalignment="left", verticalalignment="top", xycoords="axes fraction")
    plt.legend(loc=(0,0), ncol=1, bbox_to_anchor=(1.03,0), fontsize=15)
    plt.axis([1e-7, 1e19, 1e0, 1e10])

    r"""Interaction Timescales"""
    ax2 = axs[1]
    plt.sca(ax2)

    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_proton_syn(),
        label=r"$\rm{p}$ synchrotron",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_proton_compton(),
        label=r"$\rm{p}$ inverse Compton",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_proton_bethe_heitler(),
        label=r"$\rm{p} \, \gamma \rightarrow \rm{p} \, \rm{e}^\pm$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_proton_photopion(),
        label=r"$\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_proton_proton_proton(),
        label=r"$\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_pion_decay(),
        label=r"$\pi^\pm$ decay",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_t_muon_decay(),
        label=r"$\mu^\pm$ decay",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_lep(),
        result_am3.get_t_pair_syn(),
        label=r"$\rm{e}^\pm$ synchrotron",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_lep(),
        result_am3.get_t_pair_compton(),
        label=r"$\rm{e}^\pm$ inverse Compton",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_photons(), 
        result_am3.get_t_photon_annihilation(),
        label=r"$\gamma \, \gamma \rightarrow \rm{e}^\pm$",
        linewidth=3.0
    )
    plt.plot(
        [result_am3.get_egrid_lep()[0], result_am3.get_egrid_had()[-1]],
        np.full(2, result_am3.get_escape_timescale()),
        label=r"Escape ($R/c$)",
        linewidth=3.0,
        color="black"
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E^\prime$ [eV]")
    plt.ylabel(r"$t^\prime$ [s]")
    plt.annotate("Interaction Timescales", (0.01, 0.99), fontsize=15, horizontalalignment="left", verticalalignment="top", xycoords="axes fraction")
    plt.legend(loc=(0,0), ncol=1, bbox_to_anchor=(1.03,0), fontsize=15)
    plt.axis([1e7, 1e19, 1e-10, 1e15])

    r"""Secondary Particle Densities"""
    ax3 = axs[2]
    plt.sca(ax3)

    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_protons() * result_am3.get_egrid_had() * u.eV.to(u.GeV),
        label=r"$\rm{p}$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_pions() * result_am3.get_egrid_had() * u.eV.to(u.GeV),
        label=r"$\pi^\pm$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_had(),
        result_am3.get_muons() * result_am3.get_egrid_had() * u.eV.to(u.GeV),
        label=r"$\mu^\pm$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_lep(),
        result_am3.get_pairs() * result_am3.get_egrid_lep() * u.eV.to(u.GeV),
        label=r"$\rm{e}^\pm$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_photons(),
        result_am3.get_photons() * result_am3.get_egrid_photons() * u.eV.to(u.GeV),
        label=r"$\gamma$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_photons(),
        result_am3.get_photons_except_injected() * result_am3.get_egrid_photons() * u.eV.to(u.GeV),
        label=r"$\gamma$ except injection"
    )
    plt.plot(
        result_am3.get_egrid_neutrinos(),
        result_am3.get_neutrinos() * result_am3.get_egrid_neutrinos() * u.eV.to(u.GeV),
        label=r"$\nu + \bar{\nu}$ (all flavors)",
        linewidth=3.0
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E^\prime$ [eV]")
    plt.ylabel(r"$E^{\prime2} dN/dE^\prime$ [GeV cm$^{-3}$]")
    plt.annotate("Secondary Particle Densities", (0.01, 0.99), fontsize=15, horizontalalignment="left", verticalalignment="top", xycoords="axes fraction")
    plt.legend(loc=(1.03,0), fontsize=15, frameon=1, ncol=1)
    plt.axis([1e-7, 1e19, 1e-30, 1e10])

    plt.show()

def plot_2211p09972_NGC1068_95CL(plot_neutrino=True, plot_photon=True):
    # https://icecube.wisc.edu/data-releases/2022/11/evidence-for-neutrino-emission-from-the-nearby-active-galaxy-ngc-1068/
    # https://arxiv.org/abs/2211.09972

    # Load NGC 1068 spectrum
    (E_bins,
    best_fit,
    low_95,
    up_95) = np.genfromtxt("./data/ps_data_release/resources/Fig4_SED/ngc1068_spectrum_95.txt", skip_header=True).T

    E_bins *= u.GeV.to(u.eV)
    best_fit *= 3.0# three neutrino flavors
    best_fit *= u.TeV.to(u.erg)
    low_95 *= 3.0# three neutrino flavors
    low_95 *= u.TeV.to(u.erg)
    up_95 *= 3.0# three neutrino flavors
    up_95 *= u.TeV.to(u.erg)

    # Load 0.1 to 100 GeV gamma-ray data from Fermi
    (Efgl_E_bins,
    Efgl_flux,
    Efgl_xerr_low,
    Efgl_xerr_up,
    Efgl_yerr_low,
    Efgl_yerr_up,
    Efgl_UL_flag) = np.genfromtxt("./data/ps_data_release/resources/Fig4_SED/gammaray_0.1_to_100_GeV.txt", skip_header=True).T

    Efgl_E_bins *= u.GeV.to(u.eV)
    Efgl_xerr_low *= u.GeV.to(u.eV)
    Efgl_xerr_up *= u.GeV.to(u.eV)
    Efgl_flux *= u.TeV.to(u.erg)
    Efgl_yerr_low *= u.TeV.to(u.erg)
    Efgl_yerr_up *= u.TeV.to(u.erg)

    # Load >200 GeV gamma-ray upper limits from Magic
    (magic_E_bins,
    magic_flux,
    magic_err_low,
    magic_err_up,
    magic_UL_flag) = np.genfromtxt("./data/ps_data_release/resources/Fig4_SED/gammaray_above_200_GeV.txt", skip_header=True).T

    magic_E_bins *= u.GeV.to(u.eV)
    magic_flux *= u.TeV.to(u.erg)
    magic_err_low *= u.TeV.to(u.erg)
    magic_err_up *= u.TeV.to(u.erg)

    if plot_neutrino:
        # NGC 1068 spectrum
        plt.plot(E_bins, low_95, color="#343E78", linestyle="--")
        plt.plot(E_bins, up_95, color="#343E78", linestyle="--")
        plt.plot(E_bins, best_fit, color="#343E78", linestyle="-")
        plt.fill_between(E_bins, low_95, up_95, color="#343E78", alpha=0.5, label=r"IceCube 95% C.L.")

    if plot_photon:
        # 0.1 to 100 GeV gamma-ray observations
        UL_mask = Efgl_UL_flag == 1
        plt.errorbar(Efgl_E_bins[~UL_mask], Efgl_flux[~UL_mask],
                    xerr=[Efgl_xerr_low[~UL_mask], Efgl_xerr_up[~UL_mask]],
                    yerr=[Efgl_yerr_low[~UL_mask], Efgl_yerr_up[~UL_mask]],
                    fmt="o", color="#33a02c",
                    markersize=1.5, linestyle="",
                    label="4FGL-DR2")# ref 33, 43 in 2211.09972
        # 0.1 to 100 GeV gamma-ray upper limit
        plt.errorbar(Efgl_E_bins[UL_mask], Efgl_flux[UL_mask],
                    xerr=[Efgl_xerr_low[UL_mask], Efgl_xerr_up[UL_mask]],
                    yerr=[Efgl_yerr_low[UL_mask], Efgl_yerr_up[UL_mask]],
                    fmt="o", color="#33a02c", capthick=0,
                    markersize=0., linestyle="", uplims=True)
    
        # >200 GeV gamma-ray upper limits
        UL_mask = magic_UL_flag == 1
        plt.errorbar(magic_E_bins[UL_mask], magic_flux[UL_mask],
                    xerr=[magic_err_low[UL_mask], magic_err_up[UL_mask]],
                    yerr=magic_flux[UL_mask]/5,
                    fmt="o", color="#b2df8a", capthick=0,
                    markersize=0., linestyle="", uplims=True,
                    label="MAGIC")# ref 41 in 2211.09972

def plot_2211p09972_TXS0506p056_68CL():
    (txs_E_bins,
    txs_best_fit,
    txs_low_68,
    txs_up_68) = np.genfromtxt("./data/ps_data_release/resources/Fig5_Flux_Comparison/txs0506+056_spectrum_68.txt", skip_header=1).T

    txs_E_bins *= u.GeV.to(u.eV)
    txs_best_fit *= 3.0# three neutrino flavors
    txs_best_fit *= u.TeV.to(u.erg)
    txs_low_68 *= 3.0# three neutrino flavors
    txs_low_68 *= u.TeV.to(u.erg)
    txs_up_68 *= 3.0# three neutrino flavors
    txs_up_68 *= u.TeV.to(u.erg)

    plt.plot(txs_E_bins, txs_low_68, color="#E37222", linestyle="--")
    plt.plot(txs_E_bins, txs_up_68, color="#E37222", linestyle="--")
    plt.plot(txs_E_bins, txs_best_fit, color="#E37222", linestyle="-")
    plt.fill_between(txs_E_bins, txs_low_68, txs_up_68, color="#E37222", alpha=0.5, label=r"IceCube 68% C.L.")

def interpolate_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(energy, flux_low, flux_up):
    log_energy = np.log10(energy)
    log_flux_low = np.log10(flux_low)
    log_flux_up = np.log10(flux_up)

    f_low = interp1d(log_energy, log_flux_low, kind="linear")
    f_up = interp1d(log_energy, log_flux_up, kind="linear")

    log_energy_dense = np.linspace(log_energy.min(), log_energy.max(), 200)
    energy_dense = 10**log_energy_dense
    interp_low = 10**f_low(log_energy_dense)
    interp_up = 10**f_up(log_energy_dense)

    return energy_dense, interp_low, interp_up

def plot_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(source_name):
    """
    NGC 4151 and CGCG 420-015 are from https://arxiv.org/abs/2406.06684
    Circinus Galaxy is from https://arxiv.org/abs/2602.10208
    NGC 7469 is from https://arxiv.org/abs/2510.13403
    """

    df = pd.read_csv(f"./data/{source_name}_neutrino.csv")

    energy = df["Energy [GeV]"] * u.GeV.to(u.eV)
    flux_low = df["Flux Low [GeV cm^-2 s^-1]"] * u.GeV.to(u.erg)
    flux_up = df["Flux Up [GeV cm^-2 s^-1]"] * u.GeV.to(u.erg)

    energy_dense, interp_low, interp_up = interpolate_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(energy, flux_low, flux_up)

    plt.plot(energy_dense, interp_low, linestyle="--", color="k")
    plt.plot(energy_dense, interp_up, linestyle="--", color="k")
    plt.fill_between(energy_dense, interp_low, interp_up, color="k", alpha=0.5, label="IceCube 68% C.L.")

def plot_neutrino_flux(source_name):
    if source_name == "NGC_1068":
        plot_2211p09972_NGC1068_95CL(plot_neutrino=True, plot_photon=False)
    elif source_name == "TXS_0506p056":
        plot_2211p09972_TXS0506p056_68CL()
    elif source_name == "NGC_4151" or "CGCG_420m015" or "Circinus_Galaxy" or "NGC_7469":
        plot_neutrino_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(source_name)
    else:
        print("The source is not 'NGC_1068', 'TXS_0506p056', 'CGCG_420m015', 'Circinus_Galaxy', 'NGC_4151' or 'NGC_7469', no observation data is plotted.")

def plot_mmdc(source_name):
    # https://www.mmdc.am/

    if source_name == "NGC_1068":
        dataset_path = "./data/NGC1068_April062008_July102018.csv"
        skip_catalogs = ["3FHL", "4FGL-DR3", "4FGL-DR4", "ASAS-SN"]
    elif source_name == "TXS_0506p056":
        dataset_path = "./data/TXS0506+056_April062008_July102018.csv"
        skip_catalogs = []
    else:
        print("The source is not 'NGC_1068' or 'TXS_0506p056', no mmdc data is plotted.")
        return

    data = pd.read_csv(dataset_path)
    
    frequency = data["frequency"].values * u.Hz
    energy = frequency.to(u.eV, equivalencies=u.spectral())
    
    flux = data["flux"].values * u.erg
    flux = flux.to(u.erg)
    
    yerr = data["flux_err"].values * u.erg
    yerr = yerr.to(u.erg)
    
    groups = data.groupby("catalog")
    
    colors = ["r", "g", "b", "y", "c", "m", "k"]
    markers = ["o", "s", "^", "D", "v", "p", "H"]# "*", "+", , "x"
    color_marker_combinations = list(itertools.product(colors, markers))
    
    catalog_labels = {}
    
    for i, (name, group) in enumerate(groups):
        if name in skip_catalogs:
            continue

        color, marker = color_marker_combinations[i % len(color_marker_combinations)]
    
        # check if it is upper limit (UL)
        upper_limit = group["flag"] == "UL"
        yerr = group["flux_err"]
    
        # plot data with upper limit, 
        if upper_limit.any():
            if name not in catalog_labels:# only add label the first time
                plt.errorbar(
                    energy[group.index][upper_limit],
                    group["flux"][upper_limit],
                    yerr=yerr[upper_limit],
                    fmt=marker,
                    label=name,
                    color=color,
                    alpha=0.7,
                    uplims=True# mark as having upper limit
                )
                catalog_labels[name] = True# label added
        # plot data without upper limit
        if name not in catalog_labels:# only add label the first time
            plt.errorbar(
                energy[group.index][~upper_limit],
                group["flux"][~upper_limit],
                yerr=yerr[~upper_limit],
                fmt=marker,
                label=name,
                color=color,
                alpha=0.7
            )
            catalog_labels[name] = True# label added
        # plot data with no label
        else:
            plt.errorbar(
                energy[group.index][~upper_limit],
                group["flux"][~upper_limit],
                yerr=yerr[~upper_limit],
                fmt=marker,
                color=color,
                alpha=0.7
            )

def plot_gamma_ray_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(source_name):
    """
    CGCG 420-015 is from https://arxiv.org/abs/2511.06707
    Circinus Galaxy and NGC 4151 are from https://arxiv.org/abs/2312.16089
    NGC 7469 is from https://arxiv.org/abs/2510.19662
    """

    df = pd.read_csv(f"./data/{source_name}_gamma.csv")

    energy_gev = df["Energy [GeV]"].values * u.GeV
    energy_ev = energy_gev.to(u.eV).value

    x_lo = (df["Energy [GeV]"] - df["Energy Low [GeV]"]).values * u.GeV
    x_hi = (df["Energy High [GeV]"] - df["Energy [GeV]"]).values * u.GeV
    x_errs = [x_lo.to(u.eV).value, x_hi.to(u.eV).value]

    flux_col = next((c for c in df.columns if "Flux [" in c and "UL" not in c and "LL" not in c and "Error" not in c), None)
    ul_col = next((c for c in df.columns if "UL" in c), None)
    ll_col = next((c for c in df.columns if "LL" in c), None)
    err_col = next((c for c in df.columns if "Error" in c), None)

    ref_col = flux_col if flux_col else ul_col
    if "GeV cm^-2 s^-1" in ref_col:
        unit = u.GeV / (u.cm**2 * u.s)
    elif "10^-7 MeV" in ref_col:
        unit = 1e-7 * u.MeV / (u.cm**2 * u.s)
    elif "10^-8 MeV" in ref_col:
        unit = 1e-8 * u.MeV / (u.cm**2 * u.s)
    else:
        raise ValueError(f"Unknown unit in column: {ref_col}")

    def to_erg_array(series):
        return (series.values * unit).to(u.erg / (u.cm**2 * u.s)).value

    if "flag" in df.columns:
        is_ul = df["flag"].str.strip() == "UL"
    else:
        is_ul = pd.Series([False] * len(df))

    if (~is_ul).any():
        idx = ~is_ul
        y_center = to_erg_array(df.loc[idx, flux_col])
        
        if ll_col and ul_col:
            y_low = to_erg_array(df.loc[idx, ll_col])
            y_high = to_erg_array(df.loc[idx, ul_col])
            y_errs = np.array([y_center - y_low, y_high - y_center])
            
            plt.errorbar(
                energy_ev[idx],
                y_center, 
                xerr=[x_errs[0][idx], x_errs[1][idx]], 
                yerr=y_errs,
                fmt="o",
                color="#33a02c",
                markersize=1.5,
                linestyle=""
            )
        else:
            y_err = to_erg_array(df.loc[idx, err_col]) if err_col else None
            plt.errorbar(
                energy_ev[idx],
                y_center, 
                xerr=[x_errs[0][idx], x_errs[1][idx]], 
                yerr=y_err,
                fmt="o",
                color="#33a02c",
                markersize=1.5,
                linestyle=""
            )

    if is_ul.any():
        idx = is_ul
        y_ul = to_erg_array(df.loc[idx, ul_col])
        
        plt.errorbar(
            energy_ev[idx],
            y_ul,
            xerr=[x_errs[0][idx], x_errs[1][idx]], 
            yerr=y_ul * 0.2,
            uplims=True,
            fmt="o",
            color="#33a02c",
            capthick=0,
            markersize=0.0,
            linestyle="",
            label="Fermi LAT"
        )

def plot_photon_flux(source_name, simplified_plot=False):
    if source_name == "NGC_1068":
        plot_2211p09972_NGC1068_95CL(plot_neutrino=False, plot_photon=True)
        plot_mmdc(source_name)
    elif source_name == "TXS_0506p056":
        plot_mmdc(source_name)
    elif source_name == "NGC_4151" or "CGCG_420m015" or "Circinus_Galaxy" or "NGC_7469":
        plot_gamma_ray_flux_NGC_4151_CGCG_420m015_Circinus_Galaxy_NGC_7469(source_name)
    else:
        print("The source is not 'NGC_1068', 'TXS_0506p056', 'CGCG_420m015', 'Circinus_Galaxy', 'NGC_4151' or 'NGC_7469', no observation data is plotted.")

def plot_observer_frame_flux(
    result_am3,
    source_name,
    redshift,
    schwarzschild_radius=None,
    neutrino_flux_only=False,
    neutrino_flux_only_color=None,
    neutrino_flux_only_alpha=None,
    neutrino_flux_only_label=None,
    neutrino_flux_only_zorder=None,
    simplified_plot=False,
    config_path="./runs/run_0.json"
):
    energy_conversion, spectrum_conversion, ebl_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=result_am3.get_egrid_photons(),
        energy_grid_in="comoving_frame"
    )
    radius = const.c.cgs.value * result_am3.get_escape_timescale()
    spectrum_conversion *= comoving_frame_density2comoving_frame_luminostiy_integrand(radius, schwarzschild_radius)

    if neutrino_flux_only:
        x_energy = result_am3.get_egrid_neutrinos() * energy_conversion
        y_flux = result_am3.get_neutrinos() * (result_am3.get_egrid_neutrinos() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion

        plt.plot(
            x_energy,
            y_flux,
            c=neutrino_flux_only_color,
            alpha=neutrino_flux_only_alpha,
            label=neutrino_flux_only_label,
            zorder=neutrino_flux_only_zorder,
            linewidth=2.0
        )
        return x_energy, y_flux

    if simplified_plot:
        plt.figure(figsize=(6, 5))
    else:
        plt.figure(figsize=(15, 7))

    if not simplified_plot:
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_injected_electrons_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of injected $\rm{e}^-$",
            linestyle="--",
            linewidth=3.0,
            color="black"
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_annihilation_pairs_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\gamma \, \gamma \rightarrow \rm{e}^\pm$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_bethe_heitler_pairs_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \rm{e}^\pm$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_photo_pion_pairs_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_proton_proton_pairs_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_protons_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\rm{p}$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_pions_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\pi$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_muons_syn_compton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from syn and IC of $\mu$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_pi0_decay_photopion() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from decay of $\pi^0$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
            linestyle="--",
            linewidth=3.0
        )
        plt.plot(
            result_am3.get_egrid_photons() * energy_conversion,
            result_am3.get_photons_pi0_decay_proton_proton() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
            label=r"$\gamma$ from decay of $\pi^0$ produced by $\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$",
            linestyle="--",
            linewidth=3.0
        )

    plt.plot(
        result_am3.get_egrid_photons() * energy_conversion,
        result_am3.get_photons() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
        c="c",
        label=r"$\gamma$",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_photons() * energy_conversion,
        result_am3.get_photons_except_injected() * (result_am3.get_egrid_photons() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion * ebl_absorption,
        c="b",
        label=r"$\gamma$ except injection",
        linewidth=3.0
    )
    plt.plot(
        result_am3.get_egrid_neutrinos() * energy_conversion,
        result_am3.get_neutrinos() * (result_am3.get_egrid_neutrinos() * energy_conversion) * u.eV.to(u.erg) * spectrum_conversion,
        c="orange",
        label=r"$\nu + \bar{\nu}$ (all flavors)",
        linewidth=3.0
    )

    plot_neutrino_flux(source_name)
    plot_photon_flux(source_name)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(r"$E$ [eV]")
    plt.ylabel(r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]")
    plt.title(format_name(source_name)+" Secondary Particle Fluxes (Observer Frame)")

    if simplified_plot:
        if source_name == "NGC_1068":
            plt.axis([1e2, 1e14, 1e-13, 1e-8])
        elif source_name == "TXS_0506p056":
            plt.axis([1e2, 1e16, 1e-14, 1e-11])
        elif source_name == "Circinus_Galaxy":
            plt.axis([1e6, 1e15, 1e-14, 1e-9])
        elif source_name == "NGC_7469":
            plt.axis([1e6, 1e18, 1e-15, 1e-11])
        else:
            plt.axis([1e6, 1e15, 1e-14, 1e-10])
    else:
        if source_name == "NGC_1068":
            plt.axis([1e-6, 1e15, 1e-16, 1e-7])
        elif source_name == "TXS_0506p056":
            plt.axis([1e-6, 1e16, 1e-15, 1e-10])
        else:
            plt.axis([1e-6, 1e18, 1e-16, 1e-7])

    ax = plt.gca()
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    # for data outside of the plot, don't show it on legend
    handles, labels = ax.get_legend_handles_labels()
    filtered_handles = []
    filtered_labels = []
    for handle, label in zip(handles, labels):
        is_visible = False
        xdata, ydata = None, None

        # Case 1: Errorbar containers
        if isinstance(handle, ErrorbarContainer):
            main_line = handle.lines[0]
            xdata = main_line.get_xdata()
            ydata = main_line.get_ydata()

        # Case 2: Standard Line2D plots
        elif hasattr(handle, 'get_xdata'):
            xdata = handle.get_xdata()
            ydata = handle.get_ydata()

        # Case 3: PolyCollections (like fill_between / shaded bands)
        elif hasattr(handle, 'get_paths'):
            for path in handle.get_paths():
                bbox = path.get_extents()
                if not (bbox.x1 < xmin or bbox.x0 > xmax or bbox.y1 < ymin or bbox.y0 > ymax):
                    is_visible = True
                    break

        # Evaluate visibility for lines & errorbars (safely stripping Astropy units)
        if xdata is not None and ydata is not None:
            # Strip Astropy units if present, falling back to raw data
            x_vals = xdata.value if hasattr(xdata, 'value') else xdata
            y_vals = ydata.value if hasattr(ydata, 'value') else ydata
            x_vals = np.asarray(x_vals)
            y_vals = np.asarray(y_vals)

            is_visible = np.any((x_vals >= xmin) & (x_vals <= xmax) & (y_vals >= ymin) & (y_vals <= ymax))

        if is_visible:
            filtered_handles.append(handle)
            filtered_labels.append(label)

    if simplified_plot:
        ax.legend(filtered_handles, filtered_labels, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=15, frameon=1, ncols=2)
    else:
        ax.legend(
            filtered_handles,
            filtered_labels,
            loc="center left",
            bbox_to_anchor=(1.02, 0.5),
            fontsize=12,
            frameon=1,
            ncols=2
        )
        plt.tight_layout()

    run_name, _, _, _, _, _, _ = read_json(config_path)
    if simplified_plot:
        plt.savefig(f"./plots/{source_name}_{run_name}_simplified.pdf", dpi=600, bbox_inches="tight")
    else:
        plt.savefig(f"./plots/{source_name}_{run_name}_full.pdf", dpi=600, bbox_inches="tight")

    plt.show()

    # to match `if neutrino_flux_only:` logic
    return None, None

def plot_diffuse_flux(observation_method, color, test_mode=False):
    if observation_method == "Combined Fit":
        df = pd.read_csv("./data/diffuse_flux_combined_fit_2507p22234.csv")
    elif observation_method == "MESE":
        df = pd.read_csv("./data/diffuse_flux_MESE_2507p22234.csv")
    else:
        raise ValueError("observation_method must be 'Combined Fit' or 'MESE'.")

    energy = df["Energy [TeV]"].values * u.TeV.to(u.eV)
    flux_unit_gev = 1e-8 * u.GeV / (u.cm**2 * u.s * u.sr)

    x_lo = (df["Energy [TeV]"] - df["Energy Low [TeV]"]).values * u.TeV.to(u.eV)
    x_hi = (df["Energy High [TeV]"] - df["Energy [TeV]"]).values * u.TeV.to(u.eV)
    x_errs = [x_lo, x_hi]

    flux_col = next((c for c in df.columns if "Flux [" in c and "UL" not in c and "LL" not in c and "Error" not in c), None)
    ul_col = next((c for c in df.columns if "UL" in c), None)
    ll_col = next((c for c in df.columns if "LL" in c), None)

    def to_energy_flux_erg(series, energy_quantity):
        flux = series.values * flux_unit_gev
        if test_mode:
            target_unit = u.GeV / (u.cm**2 * u.s * u.sr)
        else:
            target_unit = u.erg / (u.cm**2 * u.s * u.sr)
        return flux.to(target_unit).value

    if test_mode:
        FLAVOR_AND_ALL_SKY = 1.0
    else:
        FLAVOR_AND_ALL_SKY = 3.0 * (4.0 * np.pi)
    
    if "flag" in df.columns:
        is_ul = df["flag"].str.strip() == "UL"
    else:
        is_ul = pd.Series([False] * len(df))

    if (~is_ul).any():
        idx = ~is_ul

        y_center = to_energy_flux_erg(df.loc[idx, flux_col], energy[idx])
        y_center *= FLAVOR_AND_ALL_SKY
        y_low = to_energy_flux_erg(df.loc[idx, ll_col], energy[idx])
        y_low *= FLAVOR_AND_ALL_SKY
        y_high = to_energy_flux_erg(df.loc[idx, ul_col], energy[idx])
        y_high *= FLAVOR_AND_ALL_SKY

        y_errs = np.array([y_center - y_low, y_high - y_center])

        plt.errorbar(
            energy[idx],
            y_center, 
            xerr=[x_errs[0][idx], x_errs[1][idx]], 
            yerr=y_errs,
            fmt="o",
            color=color,
            markersize=1.5,
            linestyle="",
            label=f"{observation_method} all sky",
            zorder=4.0
        )

    if is_ul.any():
        idx = is_ul

        y_ul = to_energy_flux_erg(df.loc[idx, ul_col], energy[idx])
        y_ul *= FLAVOR_AND_ALL_SKY

        plt.errorbar(
            energy[idx],
            y_ul,
            xerr=[x_errs[0][idx], x_errs[1][idx]], 
            yerr=y_ul * 0.2,
            uplims=True,
            fmt="o",
            color=color,
            capthick=0,
            markersize=0.0,
            linestyle="",
            label=f"{observation_method} all sky",
            zorder=4.0
        )
    pass

DIFFUSE_FLUX_COLOR_DIR = {
    "Combined Fit": "darkorange",
    "MESE": "midnightblue"
}

def test_plot_diffuse_flux(test_mode):
    for observation_method in ["Combined Fit", "MESE"]:
        plot_diffuse_flux(observation_method, color=DIFFUSE_FLUX_COLOR_DIR[observation_method], test_mode=test_mode)
    
    plt.xscale("log")
    plt.yscale("log")

    if test_mode:
        plt.axis([1e12, 1e17, 1e-10, 1e-6])
    else:
        plt.axis([1e9, 1e18, 1e-15, 1e-8])

    if test_mode:
        plt.xlabel(r"$E$ [eV]")
        plt.ylabel(r"$E_\nu^2 \Phi_{\nu + \bar{\nu}}^{\mathrm{per flavor}}$ [GeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
    else:
        plt.xlabel(r"$E$ [eV]")
        plt.ylabel(r"$\nu F_\nu$ ($\nu + \bar{\nu}$ all flavors) [erg cm$^{-2}$ s$^{-1}$]")

    plt.show()