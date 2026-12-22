"""Supply the one legacy resource API used by KiSAO and BioSimulators-utils.

Setuptools 82 removed pkg_resources. Both consumers load data from unpacked
wheels, so the standard library can return the installed file directly.
This module is on the adapter and validator paths only.
"""

from importlib.resources import files
from pathlib import Path


def resource_filename(package_name: str, resource_name: str) -> str:
    """Locate a packaged data file in the isolated simulator environment."""
    resource = files(package_name).joinpath(resource_name)
    if not isinstance(resource, Path):
        raise TypeError(f"Expected an unpacked wheel for {package_name}")
    return str(resource)
