# a2m3

[![arXiv](https://img.shields.io/badge/arXiv-2607.27658-b31b1b.svg)](https://arxiv.org/abs/2607.27658)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24736202.svg)](https://doi.org/10.5281/zenodo.24736202)

We used [Astrophysical Multimessenger Modeling (AM3)](https://am3.readthedocs.io/en/latest/index.html) (Klinger et al., ApJS 275, 4, 2024) to simulate the neutrino flux, X-ray flux and gamma-ray flux of Active Galaxies (NGC 1068, TXS 0506+056, NGC 4151, CGCG 420-015, Circinus Galaxy and NGC 7469). And we showed that the diffuse neutrino flux can be explained with ~800 to 1000 such Active Galaxies. Please see [[2607.27658] _On the Blueprint of Active Galaxies Producing Neutrinos_](https://arxiv.org/abs/2607.27658) for our paper.

This repository contains the code of the paper, and the headers of the data files. Release [`v1.0.0`](https://github.com/chenlinear/a2m3/releases/tag/v1.0.0) is the version for the published paper and is archived on Zenodo at [doi:10.5281/zenodo.24736202](https://doi.org/10.5281/zenodo.24736202). The earlier commits hold the code of arXiv v1.

## Contents

- `data/`: headers of the data files. See [Data](#data).
- `runs/`: json configurations. `run_0.json` is a small test run, `run_13.json` is run A (pγ only) and `run_15.json` is run B (pγ and pp). Please fill out `"path"` (the same in all run files) before using the code. Units: `mag_field` [G], `radius` [cm], `pp_target_proton_density` [cm⁻³], `*_injection_luminosity` [erg s⁻¹], `proton_min_energy`, `electron_temperature` and `photon_temperature` [eV].
- `src/`: Python modules used by the steps.
- `steps/`: Steps 1–4 write their large outputs to the `"path"` of the run file. `step_05_plots.py` writes the plots of the paper in `plots/` and the best fit tables in `results/`. `step_06_success_rate.py` counts the success rates of the runs.
- `tests/`: `simulate.ipynb` and `test_src.ipynb`, which test the code in `src/`.

## Installation

- Python 3.12.5.
- [AM3](https://am3.readthedocs.io/en/latest/index.html) with its Python interface. Please follow the AM3 documentation to install AM3.
- Python packages: `numpy`, `matplotlib`, `scipy`, `pandas`, `pyarrow`, `astropy`, `gammapy` v1.2, `requests` and `jupyter`.

Please activate the Python environment before running the scripts. The `.sh` scripts expect this repository at `~/a2m3`. The Python scripts find `data/`, `runs/`, `results/` and `plots/` from their own location, so they run from any directory.

## Data

The `.csv` files in `data/` contain only their headers, which give the columns and units that the code expects. In `sed_*.csv`, `freq_hz` is in Hz, `nufnu` and `nufnu_err` are in erg cm⁻² s⁻¹, and `mjd_start` and `mjd_end` are in MJD. Please get the data from these sources:

| File in `data/` | Content | Source |
| --- | --- | --- |
| `sed_*.csv` | Multiwavelength SED of each source | [Markarian Multiwavelength Data Center](https://www.mmdc.am/) (Sahakyan et al., AJ 168, 289, 2024) |
| `*_neutrino.csv` | Neutrino spectra (ν + ν̄ of all flavors), digitized from the figures of the cited papers | IceCube Collaboration, [arXiv:2406.07601](https://arxiv.org/abs/2406.07601) (NGC 4151 and CGCG 420-015), [arXiv:2602.10208](https://arxiv.org/abs/2602.10208) (Circinus Galaxy) and [arXiv:2510.13403](https://arxiv.org/abs/2510.13403) (NGC 7469) |
| `*_gamma.csv` | Fermi-LAT data, from tables in the cited papers, except CGCG 420-015, digitized from a figure | Murase et al. ([arXiv:2312.16089](https://arxiv.org/abs/2312.16089), NGC 4151), Ma et al. ([arXiv:2511.06707](https://arxiv.org/abs/2511.06707), CGCG 420-015) and Yang et al. ([arXiv:2510.19662](https://arxiv.org/abs/2510.19662), NGC 7469) |
| `diffuse_flux_*_2507p22234.csv` | Diffuse neutrino flux (per flavor), from Table 10 of arXiv:2507.22234 | IceCube Collaboration, [arXiv:2507.22233](https://arxiv.org/abs/2507.22233) and [arXiv:2507.22234](https://arxiv.org/abs/2507.22234) |
| `ps_data_release/` | Neutrino spectra of NGC 1068 and TXS 0506+056, and the Fermi-LAT and MAGIC data of NGC 1068. Please unzip the data release in `data/`. | The [IceCube data release](https://icecube.wisc.edu/data-releases/2022/11/evidence-for-neutrino-emission-from-the-nearby-active-galaxy-ngc-1068/) ([doi:10.21234/03fq-rh11](https://doi.org/10.21234/03fq-rh11)) of [arXiv:2211.09972](https://arxiv.org/abs/2211.09972) |
| `ebl/` | EBL model, which `src/redshift_absorption.py` downloads by itself | Domínguez et al. (MNRAS 410, 2556, 2011) |
| `CRDB_1H/`, `CRDB_AllParticles/` | Cosmic-ray proton and all-particle spectra, only for `test_plot_cosmic_ray()` | [Cosmic-Ray DataBase](https://lpsc.in2p3.fr/crdb/) (Maurin et al., A&A 569, A32, 2014; Maurin et al., Universe 6, 102, 2020) |

## Third-party code

| Path | Origin | License |
| --- | --- | --- |
| `src/simulate/pyAGNSED/` | [pyAGNSED](https://github.com/scotthgn/pyAGNSED) by Scott Hagen, a Python version of Kubota & Done, MNRAS 480, 1247 (2018) | MIT (`src/simulate/pyAGNSED/LICENSE`) |
| `src/simulate/qsosed/` except `am3sed.py` | [qsosed](https://github.com/arnauqb/qsosed) by Arnau Quera-Bofarull. Its `xspec_routines.py` comes from [OXAF](https://github.com/ADThomas-astro/oxaf) by A. D. Thomas (Thomas et al. 2016, [arXiv:1611.05165](https://arxiv.org/abs/1611.05165)). | qsosed: GPL-3.0 (`src/simulate/qsosed/LICENSE.txt`); OXAF: none stated |

Only `QSOInjectionRate`, `simulate_am3_powerlaw_proton_qso_photon()` and `test_qsosed()` use this code. We didn't use it in the paper.

## License

Our code is released under the [MIT License](LICENSE). The third-party code above keeps its own license.

## Citation

If you find this repository useful, please consider citing our work and the archived version of this repository:
```BibTeX
@article{li2026blueprint,
  title={On the Blueprint of Active Galaxies Producing Neutrinos},
  author={Li, Chen and Halzen, Francis},
  journal={arXiv preprint arXiv:2607.27658},
  year={2026}
}
@misc{li2026a2m3,
  title={a2m3: Code for "On the Blueprint of Active Galaxies Producing Neutrinos"},
  author={Li, Chen},
  year={2026},
  version={v1.0.0},
  publisher={Zenodo},
  doi={10.5281/zenodo.24736202},
  url={https://doi.org/10.5281/zenodo.24736202}
}
```