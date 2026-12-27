"""BioSimulators entry point, installed only in the adapter image."""

from importlib.metadata import version

import numpy as np
from biosimulators_utils.simulator.cli import build_cli
from core import exec_archive


def main():
    """Run the standard BioSimulators CLI."""
    # BioSimulators-utils 0.2.3 checks this legacy bytes alias removed in NumPy 2.5.
    np.sctypeDict.setdefault("a", np.bytes_)
    app = build_cli(
        cli_name="biosimulators-sbmlsim",
        cli_version=version("sbmlsim"),
        simulator_name="sbmlsim",
        simulator_version=version("sbmlsim"),
        simulator_url="https://matthiaskoenig.github.io/sbmlsim/",
        combine_archive_executer=exec_archive,
    )
    with app() as cli:
        cli.run()


if __name__ == "__main__":
    main()
