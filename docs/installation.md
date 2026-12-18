# Installation

`sbmlsim` needs python 3.14 or newer and runs on Linux, macOS and Windows. It is on [PyPI](https://pypi.org/project/sbmlsim/) together with its engine [sbmlsim-core](https://github.com/matthiaskoenig/sbmlsim-core), which comes as a binary wheel for all three platforms:

```bash
pip install sbmlsim
```

The one exception which needs a compiler is python 3.15: h5py, which writes the result files, has no wheels for it yet, so pip builds it from source. That needs a C compiler and the HDF5 library (`libhdf5-dev` on Debian and Ubuntu, `brew install hdf5` on macOS).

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
0.82.1
ScanResult(_point: 1082; PX, PY, PZ, X, Y, Z, eff, n, ... (41 variables))
```

Now continue with the [Tutorial](tutorial.md).

## Optional packages

The default install runs [PEtab SciML](petab_sciml.md) problems through sbmlsim-core. For a minimal environment, install `sbmlsim-core` alone. The following extensions add Python tools.

| feature | install |
| --- | --- |
| editing and exporting [PEtab SciML](petab_sciml.md) models | `pip install "sbmlsim[sciml-authoring]"` |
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
| [sbmlutils](https://github.com/matthiaskoenig/sbmlutils), [python-libsbml](https://sbml.org/software/libsbml/) | reading, validating and changing SBML models |
| [pymetadata](https://github.com/matthiaskoenig/pymetadata) | COMBINE archives of PEtab problems |
| [numpy](https://numpy.org), [pandas](https://pandas.pydata.org), [xarray](https://xarray.dev), [scipy](https://scipy.org), [sympy](https://www.sympy.org) | numerics, data and results |
| [h5netcdf](https://h5netcdf.org), [h5py](https://www.h5py.org), [hdf5plugin](https://github.com/silx-kit/hdf5plugin) | the netCDF files of the results, compressed with zstd |
| [sbmlmath](https://github.com/dweindl/sbmlmath) | the math of SBML as sympy expressions |
| [pint](https://pint.readthedocs.io), [pydantic](https://docs.pydantic.dev) | units and validated data |
| [petab](https://petab.readthedocs.io), [pyyaml](https://pyyaml.org) | PEtab problems (the global sensitivity analysis runs in sbmlsim-core) |
| [pkpdutils](https://github.com/matthiaskoenig/pkpdutils) | non-compartmental pharmacokinetic analysis |
| [jinja2](https://jinja.palletsprojects.com), [markupsafe](https://markupsafe.palletsprojects.com), [rich](https://rich.readthedocs.io) | reports and console output (the figures are drawn by the renderer of sbmlsim-core) |
| [latex2mathml](https://github.com/roniemartinez/latex2mathml), [typst](https://typst.app) | the formulas of the HTML report and the PDF of the Typst report |
| [pillow](https://python-pillow.github.io) | the images `python -m sbmlsim.run verify png` compares |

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
