"""Check that the package works as `pip install sbmlsim` installs it.

Run a scan and evaluate a truncated prior in isolation. With `--io` also
round-trip the result using the optional netCDF backend.

```bash
uv venv plain
uv pip install --python plain/bin/python --no-sources .
plain/bin/python -I scripts/plain_install.py
```

The job `plain install` of the workflow `ci-cd.yml` runs it, and after a
release `scripts/published_install.py` in an install of the release.
"""

import math
import sys
import tempfile
from importlib.util import find_spec
from pathlib import Path

from sbmlsim.fit.objects import Prior, PriorDistribution
from sbmlsim.resources import REPRESSILATOR_SBML
from sbmlsim.result import ScanResult
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator


def main() -> None:
    """Run the base installation checks and optionally exercise netCDF."""
    io = "--io" in sys.argv
    excluded = [
        "libsbml",
        "petab",
        "petab_sciml",
        "sbmlmath",
        "PIL",
        "scipy",
        "lxml",
        "jinja2",
        "markupsafe",
        "latex2mathml",
        "typst",
        "antimony",
        "pkpdutils",
        "hdf5plugin",
    ]
    if not io:
        excluded.extend(["h5py", "h5netcdf"])
    for name in excluded:
        if find_spec(name) is not None:
            raise SystemExit(f"The base install pulled in unexpected module {name!r}.")
    scan = Scan(
        Simulation(end=10, steps=10),
        [Dimension("dim_n", values={"n": [2.0, 3.0]})],
    )
    result = Simulator(n_workers=1).run(REPRESSILATOR_SBML, scan)
    if result.ds.sizes["dim_n"] != 2 or result.ds.sizes["time"] != 11:
        raise SystemExit("Unexpected scan dimensions.")
    prior = Prior(PriorDistribution.NORMAL, (0.0, 1.0))
    if not math.isfinite(prior.log_density(9.5, 9.0, 10.0)):
        raise SystemExit("Invalid truncated prior density.")
    print(f"Base scan of {result}")
    if not io:
        return
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "result.nc"
        result.to_netcdf(path)
        again = ScanResult.from_netcdf(path)
    if not again.ds.identical(result.ds):
        raise SystemExit("The result read from netCDF differs from the one written.")
    print(f"netCDF round trip of {again}")


if __name__ == "__main__":
    main()
