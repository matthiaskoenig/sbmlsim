"""PEtab v2 layer of the parameter fitting.

An `sbmlsim` optimization problem is written as a PEtab v2 problem and a PEtab
v2 problem is read into an optimization problem, i.e., a fit of `sbmlsim` is
exchanged with the tools of the PEtab ecosystem and a problem of the PEtab
benchmark collection is fitted with `sbmlsim`.

PEtab does not express everything an `sbmlsim` fit is, e.g. the units of the
data, the settings of the fit or what a fit does with a subset of the data.
What the tables do not hold goes into the `sbmlsim` extension of the problem,
so a problem which is written and read again is the fit it started from, and
`sbmlsim.fit.petab_v2.gaps` reports what an export loses for other tools.

A problem on disk is read, simulated and evaluated by sbmlsim-core, see
`sbmlsim.fit.petab_v2.core`: `log_likelihood` and its siblings take its YAML
file, while `from_petab` builds the problem of `sbmlsim` from it.
"""

from typing import TYPE_CHECKING, Any

from sbmlsim.fit.petab_v2.core import read_problem
from sbmlsim.fit.petab_v2.extension import (
    EXTENSION_ID,
    EXTENSION_VERSION,
    SbmlsimExtension,
)
from sbmlsim.fit.petab_v2.gaps import (
    GAPS,
    Gap,
    GapKind,
    gaps_of_problem,
    gaps_table,
)
from sbmlsim.fit.petab_v2.likelihood import (
    chi2,
    gradient,
    log_likelihood,
    log_prior,
    unnorm_log_posterior,
)

if TYPE_CHECKING:
    from sbmlsim.fit.petab_v2.export import PetabExporter, to_petab, to_petab_problems
    from sbmlsim.fit.petab_v2.reader import PetabReader, from_petab


def __getattr__(name: str) -> Any:
    """Load the fitting machinery on demand."""
    if name in {"PetabReader", "from_petab"}:
        from sbmlsim.fit.petab_v2 import reader

        return getattr(reader, name)
    if name in {"PetabExporter", "to_petab", "to_petab_problems"}:
        from sbmlsim.fit.petab_v2 import export

        return getattr(export, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EXTENSION_ID",
    "EXTENSION_VERSION",
    "GAPS",
    "Gap",
    "GapKind",
    "PetabExporter",
    "PetabReader",
    "SbmlsimExtension",
    "chi2",
    "from_petab",
    "gaps_of_problem",
    "gaps_table",
    "gradient",
    "log_likelihood",
    "log_prior",
    "read_problem",
    "to_petab",
    "to_petab_problems",
    "unnorm_log_posterior",
]
