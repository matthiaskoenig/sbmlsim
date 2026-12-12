<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/matthiaskoenig/sbmlsim/develop/docs/images/brand/logo-dark.svg">
  <img src="https://raw.githubusercontent.com/matthiaskoenig/sbmlsim/develop/docs/images/brand/logo.svg" width="304" height="96" alt="sbmlsim">
</picture>

# sbmlsim: SBML simulation made easy
[![GitHub Actions CI/CD Status](https://github.com/matthiaskoenig/sbmlsim/actions/workflows/ci-cd.yml/badge.svg)](https://github.com/matthiaskoenig/sbmlsim/actions/workflows/ci-cd.yml)
[![Documentation](https://img.shields.io/badge/docs-sbmlsim-1d2024.svg)](https://matthiaskoenig.github.io/sbmlsim)
[![Version](https://img.shields.io/pypi/v/sbmlsim.svg)](https://pypi.org/project/sbmlsim/)
[![Python Versions](https://img.shields.io/pypi/pyversions/sbmlsim.svg)](https://pypi.org/project/sbmlsim/)
[![MIT License](https://img.shields.io/pypi/l/sbmlsim.svg)](https://opensource.org/licenses/MIT)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3597770.svg)](https://doi.org/10.5281/zenodo.3597770)

`sbmlsim` is a collection of python utilities for the simulation of models in the [Systems Biology Markup Language](https://sbml.org) (SBML), simulated with the Rust engine [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) (the model compiled to WebAssembly); [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare) compares it with [libroadrunner](https://libroadrunner.org), [COPASI](https://copasi.org) and [AMICI](https://github.com/AMICI-dev/AMICI).

Features include

- **timecourse simulations** - concatenated timecourses with changes of parameters and initial conditions, in the units of the model
- **interpolation** - drive an SBML simulation with measured data using constant, linear or natural cubic spline interpolation
- **parameter scans** - simulations over dimensions of values, simulations and models, serially or in a pool of processes, with results as labeled N-dimensional arrays with units ([xarray](https://xarray.dev))
- **simulation experiments** - models, datasets, simulations, tasks and figures of an experiment as one reproducible python object, with HTML and markdown reports
- **parameter fitting** - optimization problems from experimental data with local and global optimizers, and PEtab archives
- **sensitivity analysis** - local sensitivities and the global Morris, Sobol and FAST methods

The documentation is available at [https://matthiaskoenig.github.io/sbmlsim](https://matthiaskoenig.github.io/sbmlsim).

If you have any questions or issues please [open an issue](https://github.com/matthiaskoenig/sbmlsim/issues).

## How to cite
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.3597770.svg)](https://doi.org/10.5281/zenodo.3597770)

If you use `sbmlsim` please cite the archived software on [Zenodo](https://doi.org/10.5281/zenodo.3597770):

> König, M. (2026). *sbmlsim: SBML simulation made easy* (Version 0.73.0) [Computer software]. Zenodo. https://doi.org/10.5281/zenodo.25051562

```bibtex
@software{konig_sbmlsim,
  author    = {König, Matthias},
  title     = {sbmlsim: SBML simulation made easy},
  year      = {2026},
  month     = dec,
  version   = {0.73.0},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.25051562},
  url       = {https://doi.org/10.5281/zenodo.25051562},
}
```

## License
- Source Code: [MIT](https://opensource.org/license/MIT)
- Documentation: [CC BY-SA 4.0](http://creativecommons.org/licenses/by-sa/4.0/)
- Citation style: the bundled `src/sbmlsim/resources/references.csl` of the reports is the IEEE style of the [Citation Style Language](https://citationstyles.org) project under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/), adapted to print the version note of a software.

## Funding
Matthias König is supported by the German Research Foundation (DFG) within the Research Unit Programme FOR 5151 "QuaLiPerF (Quantifying Liver Perfusion-Function Relationship in Complex Resection - A Systems Medicine Approach)" by grant number 436883643 and by grant number 465194077 (Priority Programme SPP 2311, Subproject SimLivA).

Matthias König was supported by the Federal Ministry of Education and Research (BMBF, Germany) within the research network Systems Medicine of the Liver (LiSyM, grant number 031L0054). Matthias König has received funding from the EOSCsecretariat.eu which has received funding from the European Union's Horizon Programme call H2020-INFRAEOSC-05-2018-2019, grant Agreement number 831644.

© 2019-2026 Matthias König, [https://livermetabolism.com](https://livermetabolism.com)
