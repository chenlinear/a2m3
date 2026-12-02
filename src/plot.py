import itertools
import os

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.container import ErrorbarContainer
import astropy.units as u
import astropy.constants as const

from .utils.read_json import read_json
from .utils.paths import DATA_DIR, RUNS_DIR, PLOTS_DIR
from .load_observation_data import NON_SED_PHOTON_CATALOGS, load_neutrino_observation, load_photon_observation, load_sed, read_flux_table
from .redshift_absorption import comoving_frame_luminosity_integrand2observer_frame_flux, comoving_frame_density2comoving_frame_luminostiy_integrand

NU_F_NU_LABEL = r"$\nu F_\nu$ [erg cm$^{-2}$ s$^{-1}$]"

def format_name(text):
    replacements = {
        "_": " ",
        "p": "+",
        "m": "-",
        ".": "p"
    }
    for old, new in replacements.items():
        text = text.replace(old, new)
    return text

def set_log_axes(xlabel=r"$E$ [eV]", ylabel=NU_F_NU_LABEL):
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)

def plot_curves(curves, **default_style):
    """curves: list of (x, y, label) or (x, y, label, style), style overrides default_style"""
    for x, y, label, *style in curves:
        plt.plot(x, y, label=label, **{**default_style, **(style[0] if style else {})})

def plot_data_points(data, label, color, flux_conversion=u.eV.to(u.erg), marker="o", markersize=1.5, alpha=None, zorder=None):
    style = dict(fmt=marker, color=color, alpha=alpha, zorder=zorder, linestyle="")

    for is_ul in (False, True):
        points = data[data["is_ul"] == is_ul]
        if points.empty:
            continue

        energy = points["energy"].to_numpy()
        xerr = [points["energy_err_low"].to_numpy(), points["energy_err_up"].to_numpy()]
        flux = points["flux"].to_numpy() * flux_conversion

        if is_ul:
            plt.errorbar(energy, flux, xerr=xerr, yerr=flux * 0.2, uplims=True, capthick=0, markersize=0.0, label=label, **style)
        else:
            yerr = [points["flux_err_low"].to_numpy() * flux_conversion, points["flux_err_up"].to_numpy() * flux_conversion]
            plt.errorbar(energy, flux, xerr=xerr, yerr=yerr, markersize=markersize, label=label, **style)

        # only add label the first time
        label = None

def plot_comoving_frame_density(result_am3, source_name):
    egrid_had = result_am3.get_egrid_had()
    egrid_lep = result_am3.get_egrid_lep()
    egrid_photons = result_am3.get_egrid_photons()
    egrid_neutrinos = result_am3.get_egrid_neutrinos()
    escape_timescale = result_am3.get_escape_timescale()

    def energy_density(egrid, density):
        return egrid, density * egrid * u.eV.to(u.GeV)

    density_ylabel = r"$E^{\prime2} dN/dE^\prime$ [GeV cm$^{-3}$]"
    panels = [
        (
            "Primary Particle Densities",
            density_ylabel,
            [1e-7, 1e19, 1e0, 1e10],
            [
                (*energy_density(egrid_had, result_am3.get_injection_rate_protons() * escape_timescale), r"$\rm{p}$"),
                (*energy_density(egrid_lep, result_am3.get_injection_rate_electrons() * escape_timescale), r"$\rm{e}^-$"),
                (*energy_density(egrid_photons, result_am3.get_injection_rate_photons() * escape_timescale), r"$\gamma$"),
            ]
        ),
        (
            "Interaction Timescales",
            r"$t^\prime$ [s]",
            [1e7, 1e19, 1e-10, 1e15],
            [
                (egrid_had, result_am3.get_t_proton_syn(), r"$\rm{p}$ synchrotron"),
                (egrid_had, result_am3.get_t_proton_compton(), r"$\rm{p}$ inverse Compton"),
                (egrid_had, result_am3.get_t_proton_bethe_heitler(), r"$\rm{p} \, \gamma \rightarrow \rm{p} \, \rm{e}^\pm$"),
                (egrid_had, result_am3.get_t_proton_photopion(), r"$\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
                (egrid_had, result_am3.get_t_proton_proton_proton(), r"$\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
                (egrid_had, result_am3.get_t_pion_decay(), r"$\pi^\pm$ decay"),
                (egrid_had, result_am3.get_t_muon_decay(), r"$\mu^\pm$ decay"),
                (egrid_lep, result_am3.get_t_pair_syn(), r"$\rm{e}^\pm$ synchrotron"),
                (egrid_lep, result_am3.get_t_pair_compton(), r"$\rm{e}^\pm$ inverse Compton"),
                (egrid_photons, result_am3.get_t_photon_annihilation(), r"$\gamma \, \gamma \rightarrow \rm{e}^\pm$"),
                ([egrid_lep[0], egrid_had[-1]], np.full(2, escape_timescale), r"Escape ($R/c$)", {"color": "black"}),
            ]
        ),
        (
            "Secondary Particle Densities",
            density_ylabel,
            [1e-7, 1e19, 1e-30, 1e10],
            [
                (*energy_density(egrid_had, result_am3.get_protons()), r"$\rm{p}$"),
                (*energy_density(egrid_had, result_am3.get_pions()), r"$\pi^\pm$"),
                (*energy_density(egrid_had, result_am3.get_muons()), r"$\mu^\pm$"),
                (*energy_density(egrid_lep, result_am3.get_pairs()), r"$\rm{e}^\pm$"),
                (*energy_density(egrid_photons, result_am3.get_photons()), r"$\gamma$"),
                (*energy_density(egrid_photons, result_am3.get_photons_except_injected()), r"$\gamma$ except injection", {"linewidth": None}),
                (*energy_density(egrid_neutrinos, result_am3.get_neutrinos()), r"$\nu + \bar{\nu}$ (all flavors)"),
            ]
        ),
    ]

    fig, axs = plt.subplots(3, 1, figsize=(7, 13))
    fig.suptitle(format_name(source_name)+" (Comoving Frame)")

    for ax, (title, ylabel, axis, curves) in zip(axs, panels):
        plt.sca(ax)
        plot_curves(curves, linewidth=3.0)
        set_log_axes(r"$E^\prime$ [eV]", ylabel)
        plt.annotate(title, (0.01, 0.99), fontsize=15, horizontalalignment="left", verticalalignment="top", xycoords="axes fraction")
        plt.legend(loc="lower left", bbox_to_anchor=(1.03, 0), fontsize=15)
        plt.axis(axis)

    plt.show()

NEUTRINO_FLUX_STYLES = {
    "NGC_1068": ("#343E78", r"IceCube 95% C.L."),
    "TXS_0506p056": ("#E37222", r"IceCube 68% C.L."),
}

def plot_neutrino_flux(source_name):
    energy, best_fit, flux_low, flux_up = load_neutrino_observation(source_name)
    color, label = NEUTRINO_FLUX_STYLES.get(source_name, ("k", r"IceCube 68% C.L."))

    flux_low = flux_low * u.eV.to(u.erg)
    flux_up = flux_up * u.eV.to(u.erg)

    plt.plot(energy, flux_low, color=color, linestyle="--")
    plt.plot(energy, flux_up, color=color, linestyle="--")
    if best_fit is not None:
        plt.plot(energy, best_fit * u.eV.to(u.erg), color=color, linestyle="-")
    plt.fill_between(energy, flux_low, flux_up, color=color, alpha=0.5, label=label)

PHOTON_CATALOG_COLORS = {
    "4FGL-DR2": "#33a02c",
    "MAGIC": "#b2df8a",
    "Fermi_LAT": "#33a02c",
}

# NGC 1068 4FGL-DR2 from https://arxiv.org/abs/2211.09972 is plotted instead of the other Fermi catalogs
SED_SKIP_CATALOGS = {
    "NGC_1068": ["3FHL", "4FGL-DR3", "4FGL-DR4", "ASAS-SN"],
}

def plot_sed(source_name):
    sed = load_sed(source_name)
    if sed is None:
        return
    sed = sed[~sed["catalog"].isin(SED_SKIP_CATALOGS.get(source_name, []))]

    colors = ["r", "g", "b", "y", "c", "m", "k"]
    markers = ["o", "s", "^", "D", "v", "p", "H"]
    color_marker_combinations = itertools.cycle(itertools.product(colors, markers))

    for (catalog_name, catalog_data), (color, marker) in zip(sed.groupby("catalog"), color_marker_combinations):
        plot_data_points(catalog_data, label=catalog_name, color=color, marker=marker, markersize=None, alpha=0.7)

def plot_photon_flux(source_name):
    for catalog_name in NON_SED_PHOTON_CATALOGS[source_name]:
        plot_data_points(
            load_photon_observation(source_name, catalog_name),
            label=catalog_name.replace("_", " "),
            color=PHOTON_CATALOG_COLORS[catalog_name]
        )
    plot_sed(source_name)

SIMPLIFIED_PLOT_AXIS = {
    "NGC_1068": [1e2, 1e14, 1e-13, 1e-8],
    "TXS_0506p056": [1e2, 1e16, 1e-14, 1e-10],
    "NGC_4151": [1e2, 1e15, 1e-14, 1e-9],
    "CGCG_420m015": [1e2, 1e15, 1e-14, 1e-10],
    "Circinus_Galaxy": [1e2, 1e15, 1e-14, 1e-9],
    "NGC_7469": [1e2, 1e18, 1e-15, 1e-10],
}
FULL_PLOT_AXIS = {
    "NGC_1068": [1e-6, 1e15, 1e-16, 1e-7],
    "TXS_0506p056": [1e-6, 1e16, 1e-15, 1e-10],
}

# Photon components are plotted in the full plot only
OBSERVER_FRAME_PHOTON_COMPONENTS = [
    ("get_photons_injected_electrons_syn_compton", r"$\gamma$ from syn and IC of injected $\rm{e}^-$", {"color": "black"}),
    ("get_photons_annihilation_pairs_syn_compton", r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\gamma \, \gamma \rightarrow \rm{e}^\pm$"),
    ("get_photons_bethe_heitler_pairs_syn_compton", r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \rm{e}^\pm$"),
    ("get_photons_photo_pion_pairs_syn_compton", r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
    ("get_photons_proton_proton_pairs_syn_compton", r"$\gamma$ from syn and IC of $\rm{e}^\pm$ produced by $\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
    ("get_photons_protons_syn_compton", r"$\gamma$ from syn and IC of $\rm{p}$"),
    ("get_photons_pions_syn_compton", r"$\gamma$ from syn and IC of $\pi$"),
    ("get_photons_muons_syn_compton", r"$\gamma$ from syn and IC of $\mu$"),
    ("get_photons_pi0_decay_photopion", r"$\gamma$ from decay of $\pi^0$ produced by $\rm{p} \, \gamma \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
    ("get_photons_pi0_decay_proton_proton", r"$\gamma$ from decay of $\pi^0$ produced by $\rm{p} \, \rm{p} \rightarrow \rm{p} \, \pi / \mu \, \rm{e}^\pm \, \cdots$"),
]

def get_visible_legend_entries(ax):
    """for data outside of the plot, don't show it on legend"""
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()

    visible_handles = []
    visible_labels = []
    for handle, label in zip(*ax.get_legend_handles_labels()):
        is_visible = False
        xdata, ydata = None, None

        # Case 1: Errorbar containers
        if isinstance(handle, ErrorbarContainer):
            xdata = handle.lines[0].get_xdata()
            ydata = handle.lines[0].get_ydata()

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
            x_vals = np.asarray(xdata.value if hasattr(xdata, 'value') else xdata)
            y_vals = np.asarray(ydata.value if hasattr(ydata, 'value') else ydata)
            is_visible = np.any((x_vals >= xmin) & (x_vals <= xmax) & (y_vals >= ymin) & (y_vals <= ymax))

        if is_visible:
            visible_handles.append(handle)
            visible_labels.append(label)

    return visible_handles, visible_labels

def plot_observer_frame_flux(
    result_am3,
    source_name,
    redshift,
    column_density,
    diffuse_flux=False,
    flux_color=None,
    flux_alpha=None,
    flux_label=None,
    flux_zorder=None,
    plot_proton_flux=True,
    simplified_plot=False,
    config_path=f"{RUNS_DIR}/run_0.json",
    simulation_id=None
):
    """
    Photon fluxes are the observed fluxes, after EBL absorption and Klein-Nishina absorption by column_density [cm^-2].
    plot_proton_flux is only used when diffuse_flux is True.
    simulation_id is only used in the name of the saved plot, the name has no simulation_id if it's None.
    """
    egrid_photons = result_am3.get_egrid_photons()
    energy_conversion, spectrum_conversion, ebl_absorption, nh_absorption = comoving_frame_luminosity_integrand2observer_frame_flux(
        redshift=redshift,
        energy_grid=egrid_photons,
        energy_grid_in="comoving_frame",
        column_density=column_density
    )
    radius = const.c.cgs.value * result_am3.get_escape_timescale()
    spectrum_conversion *= comoving_frame_density2comoving_frame_luminostiy_integrand(radius)

    def observer_frame_flux(egrid, density, absorption=1.0):
        # spectrum_conversion multiplies the comoving frame energy egrid, see comoving_frame_luminosity_integrand2observer_frame_flux
        return egrid * energy_conversion, density * egrid * u.eV.to(u.erg) * spectrum_conversion * absorption

    def observer_frame_photon_flux(density):
        return observer_frame_flux(egrid_photons, density, ebl_absorption * nh_absorption)

    if diffuse_flux:
        neutrino_energy_grid, neutrino_flux = observer_frame_flux(result_am3.get_egrid_neutrinos(), result_am3.get_neutrinos())
        photon_energy_grid, photon_flux = observer_frame_photon_flux(result_am3.get_photons())
        proton_energy_grid, proton_flux = observer_frame_flux(result_am3.get_egrid_had(), result_am3.get_protons())

        # photon flux is returned but not plotted, proton flux is always returned but plotted only if plot_proton_flux
        style = dict(color=flux_color, alpha=flux_alpha, label=flux_label, zorder=flux_zorder, linewidth=2.0)
        plt.plot(neutrino_energy_grid, neutrino_flux, **style)
        if plot_proton_flux:
            plt.plot(proton_energy_grid, proton_flux, linestyle="dashed", **style)
        return neutrino_energy_grid, neutrino_flux, photon_energy_grid, photon_flux, proton_energy_grid, proton_flux

    plt.figure(figsize=(6, 5) if simplified_plot else (15, 7))

    if not simplified_plot:
        plot_curves(
            [(*observer_frame_photon_flux(getattr(result_am3, getter)()), label, *style) for getter, label, *style in OBSERVER_FRAME_PHOTON_COMPONENTS],
            linestyle="--",
            linewidth=3.0
        )

    plot_curves(
        [
            (*observer_frame_photon_flux(result_am3.get_photons()), r"$\gamma$", {"color": "c"}),
            (*observer_frame_photon_flux(result_am3.get_photons_except_injected()), r"$\gamma$ except injection", {"color": "b"}),
            (*observer_frame_flux(result_am3.get_egrid_neutrinos(), result_am3.get_neutrinos()), r"$\nu + \bar{\nu}$ (all flavors)", {"color": "orange"}),
        ],
        linewidth=3.0
    )

    plot_neutrino_flux(source_name)
    plot_photon_flux(source_name)

    set_log_axes()
    plt.title(format_name(source_name)+" Secondary Particle Fluxes (Observer Frame)")

    if simplified_plot:
        plt.axis(SIMPLIFIED_PLOT_AXIS.get(source_name, [1e6, 1e15, 1e-14, 1e-10]))
    else:
        plt.axis(FULL_PLOT_AXIS.get(source_name, [1e-6, 1e18, 1e-16, 1e-7]))

    ax = plt.gca()
    visible_handles, visible_labels = get_visible_legend_entries(ax)
    if simplified_plot:
        ax.legend(visible_handles, visible_labels, loc="upper center", bbox_to_anchor=(0.5, -0.1), fontsize=15, frameon=1, ncols=2)
    else:
        ax.legend(visible_handles, visible_labels, loc="center left", bbox_to_anchor=(1.02, 0.5), fontsize=12, frameon=1, ncols=2)
        plt.tight_layout()

    run_name, _, _, _, _, _, _ = read_json(config_path)
    plot_type = "simplified" if simplified_plot else "full"
    simulation_id_name = "" if simulation_id is None else f"_simulation_id_{simulation_id}"
    os.makedirs(PLOTS_DIR, exist_ok=True)
    plt.savefig(f"{PLOTS_DIR}/{source_name}_{run_name}{simulation_id_name}_{plot_type}.pdf", dpi=600, bbox_inches="tight")

    plt.show()

    # to match `if diffuse_flux:` logic
    return None, None, None, None, None, None

DIFFUSE_FLUX_PATHS = {
    "Combined Fit": f"{DATA_DIR}/diffuse_flux_combined_fit_2507p22234.csv",
    "MESE": f"{DATA_DIR}/diffuse_flux_MESE_2507p22234.csv",
}

def plot_diffuse_neutrino_flux(observation_method, color, test_mode=False):
    if observation_method not in DIFFUSE_FLUX_PATHS:
        raise ValueError("observation_method must be 'Combined Fit' or 'MESE'.")

    if test_mode:
        # per flavor per steradian [GeV cm^-2 s^-1 sr^-1], same as 2507.22234
        flux_conversion = u.eV.to(u.GeV)
    else:
        # all flavors and all sky [erg cm^-2 s^-1]
        flux_conversion = u.eV.to(u.erg) * 3.0 * (4.0 * np.pi)

    plot_data_points(
        read_flux_table(DIFFUSE_FLUX_PATHS[observation_method]),
        label=f"{observation_method} all sky",
        color=color,
        flux_conversion=flux_conversion,
        zorder=4.0
    )

DIFFUSE_FLUX_COLOR_DIR = {
    "Combined Fit": "darkorange",
    "MESE": "midnightblue"
}

def test_plot_diffuse_neutrino_flux(test_mode):
    for observation_method in ["Combined Fit", "MESE"]:
        plot_diffuse_neutrino_flux(observation_method, color=DIFFUSE_FLUX_COLOR_DIR[observation_method], test_mode=test_mode)

    if test_mode:
        set_log_axes(ylabel=r"$E_\nu^2 \Phi_{\nu + \bar{\nu}}^{\mathrm{per flavor}}$ [GeV cm$^{-2}$ s$^{-1}$ sr$^{-1}$]")
        plt.axis([1e12, 1e17, 1e-10, 1e-6])
    else:
        set_log_axes(ylabel=r"$\nu F_\nu$ ($\nu + \bar{\nu}$ all flavors) [erg cm$^{-2}$ s$^{-1}$]")
        plt.axis([1e9, 1e18, 1e-15, 1e-8])

    plt.show()

COSMIC_RAY_LABELS = {
    "1H": r"Cosmic Ray $p$",
    "AllParticles": "Cosmic Ray",
}

def plot_cosmic_ray(particle_type):
    if particle_type not in COSMIC_RAY_LABELS:
        raise ValueError(f"Unknown particle_type: {particle_type}")

    df = pd.read_csv(f"{DATA_DIR}/CRDB_{particle_type}/crdb_extracted.csv", comment="#", header=None)

    energy = df[3].to_numpy() * u.GeV.to(u.eV)
    # dN/dE [m^-2 s^-1 sr^-1 GeV^-1] over the full sky -> E^2 dN/dE [eV cm^-2 s^-1]
    flux_conversion = energy**2 * 4.0 * np.pi * (1 / (u.m**2 * u.s * u.GeV)).to(1 / (u.cm**2 * u.s * u.eV))

    cosmic_ray = pd.DataFrame({
        "energy": energy,
        "energy_err_low": energy - df[4].to_numpy() * u.GeV.to(u.eV),
        "energy_err_up": df[5].to_numpy() * u.GeV.to(u.eV) - energy,
        "flux": df[6].to_numpy() * flux_conversion,
        # statistical and systematic errors
        "flux_err_low": np.hypot(df[7].to_numpy(), df[9].to_numpy()) * flux_conversion,
        "flux_err_up": np.hypot(df[8].to_numpy(), df[10].to_numpy()) * flux_conversion,
        "is_ul": False,
    })

    plot_data_points(cosmic_ray, label=COSMIC_RAY_LABELS[particle_type], color="k", markersize=2.0, zorder=4.0)

def test_plot_cosmic_ray():
    for particle_type in COSMIC_RAY_LABELS:
        plot_cosmic_ray(particle_type=particle_type)
        set_log_axes()
        plt.legend()
        plt.show()