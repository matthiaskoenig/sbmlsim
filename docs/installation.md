# Installation

`sbmlsim` needs python 3.14 or newer and runs on Linux, macOS and Windows. It is on [PyPI](https://pypi.org/project/sbmlsim/) together with its engine [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core), which comes as a binary wheel for all three platforms:

```bash
pip install sbmlsim
```

Only the optional HDF5 features need h5py. If pip builds h5py from source, install a C compiler and the HDF5 headers (`libhdf5-dev` on Debian and Ubuntu, `brew install hdf5` on macOS).

To compare `sbmlsim` with libroadrunner, COPASI or AMICI, install [sbmlsim-compare](https://github.com/matthiaskoenig/sbmlsim-compare) next to it.

## With uv

With [uv](https://docs.astral.sh/uv/), add `sbmlsim` to your project, which locks it with the rest of your environment:

```bash
uv add sbmlsim
```

or install it into a virtual environment:

```bash
uv venv --python 3.14
uv pip install sbmlsim
```

## Check the installation

Import the package and run a short simulation of one of the models that ship with it:

```python
import sbmlsim
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

print(sbmlsim.__version__)
res = Simulator().run(REPRESSILATOR_SBML, Simulation(end=100))
print(res)
```

```text title="Output"
0.89.0
ScanResult(_point: 1082; PX, PY, PZ, X, Y, Z, eff, n, ... (41 variables))
```

Now continue with the [Tutorial](tutorial.md).

## Optional packages

The default installation runs simulations, fits and PEtab v2 analyses. Add the extras for the file formats and outputs you use. For example, `pip install "sbmlsim[io,pk]"` adds netCDF and non-compartmental analysis.

| feature | install |
| --- | --- |
| HTML reports, templates and MathML (Jinja2, MarkupSafe, latex2mathml) | `pip install "sbmlsim[reports]"` |
| PDF compilation with Typst, including reports | `pip install "sbmlsim[pdf]"` |
| netCDF results with gzip and HDF5 arrays (h5netcdf, h5py) | `pip install "sbmlsim[io]"` |
| [PEtab SciML](petab_sciml.md) with HDF5 weights | `pip install "sbmlsim[sciml]"` |
| Zstandard netCDF compression and reading existing Zstandard files (hdf5plugin, includes IO) | `pip install "sbmlsim[zstd]"` |
| non-compartmental pharmacokinetic analysis (pkpdutils) | `pip install "sbmlsim[pk]"` |
| release archives with Antimony export and templates | `pip install "sbmlsim[release]"` |
| all the features above | `pip install "sbmlsim[full]"` |
| comparing PNG files with `python -m sbmlsim.run verify png` | `pip install "sbmlsim[png]"` |
| the analyses as task types of [simrun](https://github.com/matthiaskoenig/simrun), which runs them on a cluster (see [simrun](run.md#simrun)) | `pip install "sbmlsim[simrun]"` |
| the service of the interactive panels of a model, `python -m sbmlsim.serve` ([fastapi](https://fastapi.tiangolo.com), [uvicorn](https://www.uvicorn.org), [anyio](https://anyio.readthedocs.io) and [httpx2](https://pypi.org/project/httpx2/), see [Interactive panels](serve.md)) | `pip install "sbmlsim[web]"` |

The engine [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) needs no extra and no build of its own: `sbmlsim-core` is a runtime dependency of sbmlsim, which the factory also reads to write the web app of a model, so every install above brings its python bindings.

## Development version

Install the current state of the `develop` branch from GitHub:

```bash
pip install git+https://github.com/matthiaskoenig/sbmlsim.git@develop
```

or with uv:

```bash
uv add "sbmlsim @ git+https://github.com/matthiaskoenig/sbmlsim.git@develop"
```

To work on `sbmlsim` itself, with the tests and the documentation, see [Development](development.md).

## Dependencies

pip installs these packages together with `sbmlsim`:

| package | used for |
| --- | --- |
| [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core) | simulating the SBML models, the analyses of a fit, the sampling and the figures |
| [sbmlutils](https://github.com/matthiaskoenig/sbmlutils) | reading, validating and changing SBML models |
| [pymetadata](https://github.com/matthiaskoenig/pymetadata) | COMBINE archives of PEtab problems |
| [numpy](https://numpy.org), [pandas](https://pandas.pydata.org), [xarray](https://xarray.dev) | numerics, data and results |
| [sympy](https://www.sympy.org) | symbolic SBML and PEtab formulas, substitutions and compilation to NumPy functions |
| [pint](https://pint.readthedocs.io), [pydantic](https://docs.pydantic.dev) | units and validated data |
| [rich](https://rich.readthedocs.io) | console output |
| [pyyaml](https://pyyaml.org) | PEtab problems (the global sensitivity analysis runs in sbmlsim-core) |

## Logging

`sbmlsim` logs its messages with the `logging` module of the standard library, under the logger `sbmlsim`, and never configures logging itself. Your application decides what is shown:

```python
import logging

logging.basicConfig(level=logging.INFO)
logging.getLogger("sbmlsim").setLevel(logging.WARNING)
```

A warning whose cause comes back on every request of the service, every figure or every bundle, e.g. a curve whose fitted noise has no prediction band, is logged once per process and cause (`sbmlsim.log.warn_once`); a run with a pool of workers logs it once per worker which meets it.

In scripts and interactive sessions you can switch on the colored output of [rich](https://rich.readthedocs.io):

```python
from sbmlsim import log

log.enable_rich_logging()
```
