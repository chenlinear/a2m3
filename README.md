
We used [Astrophysical Multimessenger Modeling (AM3)](https://am3.readthedocs.io/en/latest/index.html) to simulate the X-ray flux, gamma-ray flux and neutrino flux of Active Galaxies (NGC 1068, TXS 0506+056, NGC 4151, CGCG 420-015, the Circinus Galaxy, and NGC 7469). And we showed that the extragalactic diffuse neutrino flux can be explained with ~650 to 800 neutrino-emitting Active Galaxies. Please see [[2607.27658] _On the Blueprint of Active Galaxies Producing Neutrinos_](https://arxiv.org/abs/2607.27658) for our paper.

## Installation

Please follow [AM3 documentation](https://am3.readthedocs.io/en/latest/index.html) to install AM3 and other Python packages.

## Data

Please check the citations in the paper to download the data. We kept the header of the `.csv` files.

## Notes

- In the run `.json` files, please fill out `"path"` before using the code.
- We do not suggest using `step_02_generate_dataset_density.sh` when running large number of simulations. If you want to run the code on a server, please adjust this bash file accordingly.
- We ran `step_05_diffuse_flux_fitting_plot.ipynb` several times and used the one with the lowest $\chi^2$ values in the paper.

## Citation

If you find this repository useful, please consider citing our work:
```BibTeX
@article{li2026blueprint,
  title={On the Blueprint of Active Galaxies Producing Neutrinos},
  author={Li, Chen and Halzen, Francis},
  journal={arXiv preprint arXiv:2607.27658},
  year={2026}
}
```
