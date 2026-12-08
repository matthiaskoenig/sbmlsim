"""The example PEtab problems the app offers in its dropdown.

Every example is a committed PEtab v2 problem of this repository, so the app
needs no network and the documentation build imports no analysis to produce
one. `reference` is the log-likelihood a reader can compare the fit with, and
`reference_kind` says what kind of number it is, because the three differ and
must not be presented alike: an `optimum` is a published fitted value a fit
should reach, a `nominal` is the value at the parameter table a fit should
improve on, and `none` is a problem with no published value.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final, Literal

ReferenceKind = Literal["optimum", "nominal", "none"]

REFERENCE_KINDS: Final[tuple[ReferenceKind, ...]] = ("optimum", "nominal", "none")
"""The kinds of reference value an example carries."""


@dataclass(frozen=True)
class Example:
    """An example problem of the app.

    Attributes:
        id: the key of the example, its file name in the assets.
        title: the name shown in the dropdown.
        citation: the work the problem comes from.
        directory: the problem, relative to the root of the repository.
        reference: the log-likelihood to compare a fit with, `None` without one.
        reference_kind: what `reference` is, one of `REFERENCE_KINDS`.
        note: one line on what the example shows, for the app.
    """

    id: str
    title: str
    citation: str
    directory: str
    reference: float | None
    reference_kind: ReferenceKind
    note: str


EXAMPLES: Final[tuple[Example, ...]] = (
    Example(
        id="boehm",
        title="Boehm 2014, STAT5 dimerization",
        citation="Boehm et al., J. Proteome Res. 13 (2014) 5685",
        directory="examples/petab/Boehm_JProteomeRes2014",
        reference=-138.2,
        reference_kind="optimum",
        note="a problem of the PEtab benchmark collection, whose published optimum a fit reaches",
    ),
    Example(
        id="perelson",
        title="Perelson 1996, HIV decay",
        citation="Perelson et al., Science 271 (1996) 1582",
        directory="examples/petab/Perelson_Science1996",
        reference=None,
        reference_kind="none",
        note="the smallest of the three, a decay of two compartments",
    ),
    Example(
        id="hctz_iv",
        title="HCTZ, intravenous (whole body)",
        citation="Beermann et al. 1976, fitted in sbmlsim",
        directory="examples/petab/hctz_iv",
        reference=-10.1238,
        reference_kind="nominal",
        note="a whole-body model of 228 kB compiled in the browser, three parameters over decades",
    ),
)
"""The examples of the app, in the order of the dropdown."""
