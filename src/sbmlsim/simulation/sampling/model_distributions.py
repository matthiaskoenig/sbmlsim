"""The distributions of the parameters of an SBML model, from distrib.

A fitted parameter of a model carries the distribution of its draws as the
uncertainty of the SBML package distrib, an uncert parameter of the type
`distribution` whose math is a formula of `sbmlsim.distrib`, e.g.
`lognormal(mu, sigma, lower, upper)`; the factory of a model writes it from the
record of an adopted fit (`sbmlsim.fit.records.AdoptedRecords.parameter`).
`parameter_distributions` reads these distributions back as distributions of
`sbmlsim.simulation.sampling` and `uncertainty_dimension` draws them into the
dimension `UNCERTAINTY_DIMENSION` of a scan; `ModelDistributions` reads the
distributions and the name of the uncertainties with one parse of the SBML,
for a caller which draws one model more than once. distrib states one
distribution per parameter, so the draws are independent unless a correlation
of their normal scores is given, e.g. the one of the record of an adopted fit
(`sbmlsim.fit.records.AdoptedRecord.correlation`), which the Latin hypercube
takes as the rank correlation of a Gaussian copula.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING
from xml.etree import ElementTree as ET

import numpy as np

from sbmlsim.distrib import UNCERTAINTY_DIMENSION
from sbmlsim.domains import DOMAIN
from sbmlsim.engine import core_module
from sbmlsim.simulation.sampling.designs import lhs
from sbmlsim.simulation.sampling.distributions import (
    Distribution,
    distribution_from_dict,
)
from sbmlsim.simulation.scan import Dimension

if TYPE_CHECKING:
    from sbmlsim.uncertainty.covariance import Covariance

__all__ = [
    "MAX_SIGMA",
    "UNCERTAINTY_DIMENSION",
    "ModelDistributions",
    "distribution_from_formula",
    "parameter_distributions",
    "uncertainty_dimension",
    "uncertainty_name",
]


#: the largest sigma of a lognormal whose variance is a number:
#: `expm1(sigma**2)` overflows above it, and a lognormal that wide over any
#: bounds is the uniform of a parameter the data do not constrain
MAX_SIGMA = 26.0


def distribution_from_formula(formula: str) -> Distribution:
    """Get the distribution of a formula of distrib.

    The formula is read by sbmlsim-core (`sbmlsim_core.sampling`), the one
    grammar of `sbmlsim.distrib`.

    Args:
        formula: `lognormal(mu, sigma[, lower, upper])` (mu and sigma of the
            natural logarithm), `normal(mean, sd[, lower, upper])` or
            `uniform(lower, upper)`, with numbers as arguments (the grammar of
            `sbmlsim.distrib`).

    Returns:
        The distribution, truncated if the formula has bounds: a lognormal is
        `LogNormal(exp(mu), sqrt(expm1(sigma^2)))`.

    Raises:
        ValueError: for another formula, or for a lognormal whose sigma is so
            large that its variance is no number (`MAX_SIGMA`).
    """
    return distribution_from_dict(
        core_module("sampling").distribution_from_formula(formula)
    )


def parameter_distributions(sbml_path: Path) -> dict[str, Distribution]:
    """Get the distributions of the parameters of a model.

    Every parameter with a distrib uncertainty which states a distribution
    (an uncert parameter of the type `distribution`) has one; the domain of a
    parameter (`sbmlsim.domains`, an uncertainty named `domain`) is none.

    Args:
        sbml_path: the SBML model, the flat model a simulation runs.

    Returns:
        The distribution of every such parameter by its id.

    Raises:
        ValueError: if the file has no model, a distribution is not
            supported, see `distribution_from_formula`, or a parameter states
            two.
    """
    return _distributions(_uncertainties(sbml_path))


def uncertainty_name(sbml_path: Path) -> str:
    """Get the name the uncertainties of the parameters of a model share.

    The factory of a model names the distrib uncertainty of every parameter it
    writes after the fit the parameter was adopted from
    (`sbmlsim.fit.records.AdoptedRecords`), so the name says which fit a band
    of the draws comes from. It is provenance and no input of a draw: a model
    whose uncertainties carry no name, or more than one name, has none. The
    domains of a model (`sbmlsim.domains`, uncertainties named `domain`) are
    no uncertainties of a fit and are not counted.

    Args:
        sbml_path: the SBML model, the flat model a simulation runs.

    Returns:
        The name the uncertainties share, empty for a model whose
        uncertainties disagree or carry none.

    Raises:
        ValueError: if the file has no model.
    """
    return _name(_uncertainties(sbml_path))


def uncertainty_dimension(
    sbml_path: Path,
    draws: int,
    seed: int,
    id: str = UNCERTAINTY_DIMENSION,
    correlation: Sequence[Covariance] = (),
) -> Dimension:
    """Draw the parameters of a model which have a distribution.

    The draws are a Latin hypercube of the distributions, see
    `parameter_distributions`, with the correlation of the normal scores of
    `correlation` as the Spearman rank correlation `6 / π asin(r / 2)` of the
    values (Iman and Conover, see `lhs`), the correlation of a Gaussian copula
    of the distributions. A parameter which no correlation names, or which has
    no distribution, is independent.

    Args:
        sbml_path: the SBML model.
        draws: the number of draws, with a correlation more than the
            number of parameters with a distribution.
        seed: the seed of the Latin hypercube.
        id: the id of the dimension.
        correlation: correlations of the normal scores of parameters
            (`sbmlsim.uncertainty.Covariance` of the kind `correlation`), of
            disjoint parameters.

    Returns:
        The dimension of the draws.

    Raises:
        ValueError: if no parameter of the model has a distribution, two
            correlations share a parameter or a correlation is not one of the
            kind `correlation`.
    """
    return _dimension(
        sbml_path,
        parameter_distributions(sbml_path),
        draws,
        seed,
        id=id,
        correlation=correlation,
    )


@dataclass(frozen=True)
class ModelDistributions:
    """The distributions of the parameters of a model, read with one parse.

    A caller which needs the distributions, the name of their uncertainties
    and the draws of one model more than once, e.g. the export of the panels
    of a model (`sbmlsim.serve.export`), reads its SBML once with `read`
    instead of once per call of `parameter_distributions`, `uncertainty_name`
    and `uncertainty_dimension`, which give the same.

    Attributes:
        path: the SBML model it was read from.
        distributions: the distribution of every parameter which has one, see
            `parameter_distributions`.
        name: the name the uncertainties share, see `uncertainty_name`.
    """

    path: Path
    distributions: Mapping[str, Distribution]
    name: str

    @classmethod
    def read(cls, sbml_path: Path) -> ModelDistributions:
        """Read the distributions of the parameters of a model.

        Args:
            sbml_path: the SBML model, the flat model a simulation runs.

        Returns:
            The distributions and the name of their uncertainties.

        Raises:
            ValueError: if the file has no model, a distribution is not
                supported, see `distribution_from_formula`, or a parameter
                states two.
        """
        uncertainties = _uncertainties(sbml_path)
        return cls(
            path=sbml_path,
            distributions=_distributions(uncertainties),
            name=_name(uncertainties),
        )

    def dimension(
        self,
        draws: int,
        seed: int,
        id: str = UNCERTAINTY_DIMENSION,
        correlation: Sequence[Covariance] = (),
    ) -> Dimension:
        """Draw the parameters which have a distribution.

        Args:
            draws: the number of draws.
            seed: the seed of the Latin hypercube.
            id: the id of the dimension.
            correlation: correlations of the normal scores of parameters.

        Returns:
            The dimension of the draws, the one `uncertainty_dimension` draws
            from the SBML of `path`.

        Raises:
            ValueError: see `uncertainty_dimension`.
        """
        return _dimension(
            self.path, self.distributions, draws, seed, id=id, correlation=correlation
        )


_DISTRIB = "{http://www.sbml.org/sbml/level3/version1/distrib/version1}"
_MATH = "{http://www.w3.org/1998/Math/MathML}math"


def _uncertainties(sbml_path: Path) -> list[tuple[str, ET.Element]]:
    """Read parameter uncertainties in document order, excluding domains.

    The native document decoder rejects some distrib annotations, including
    unqualified names written by libSBML. Read the extension elements directly
    and pass their MathML to the native formula reader.
    """
    try:
        model = ET.parse(sbml_path).getroot().find("{*}model")
    except ET.ParseError as exc:
        raise ValueError(f"'{sbml_path}' has no SBML model.") from exc
    if model is None:
        raise ValueError(f"'{sbml_path}' has no SBML model.")
    return [
        (parameter.attrib["id"], uncertainty)
        for parameter in model.findall("{*}listOfParameters/{*}parameter")
        for uncertainty in parameter.findall(
            f"{_DISTRIB}listOfUncertainties/{_DISTRIB}uncertainty"
        )
        if _uncertainty_name(uncertainty) != DOMAIN
    ]


def _uncertainty_name(uncertainty: ET.Element) -> str:
    """Get the name written with or without the distrib prefix."""
    return uncertainty.get(f"{_DISTRIB}name") or uncertainty.get("name", "")


def _distributions(
    uncertainties: list[tuple[str, ET.Element]],
) -> dict[str, Distribution]:
    """Get the distributions of the parameters of a model."""
    distributions: dict[str, Distribution] = {}
    for pid, uncertainty in uncertainties:
        for child in uncertainty.findall(f"{_DISTRIB}uncertParameter"):
            if child.get(f"{_DISTRIB}type") != "distribution":
                continue
            math = child.find(_MATH)
            if math is None:
                continue
            if pid in distributions:
                raise ValueError(f"The parameter '{pid}' states two distributions.")
            formula = core_module("sbml").mathml_formula(
                ET.tostring(math, encoding="unicode")
            )
            distributions[pid] = distribution_from_formula(formula)
    return distributions


def _name(uncertainties: list[tuple[str, ET.Element]]) -> str:
    """Get the name shared by the named uncertainties."""
    names = {
        name
        for _, uncertainty in uncertainties
        if (name := _uncertainty_name(uncertainty))
    }
    return names.pop() if len(names) == 1 else ""


def _dimension(
    sbml_path: Path,
    distributions: Mapping[str, Distribution],
    draws: int,
    seed: int,
    id: str,
    correlation: Sequence[Covariance],
) -> Dimension:
    """Draw the distributions of a model, see `uncertainty_dimension`.

    Args:
        sbml_path: the SBML model, which a problem names.
        distributions: its distributions, see `parameter_distributions`.
        draws: the number of draws.
        seed: the seed of the Latin hypercube.
        id: the id of the dimension.
        correlation: correlations of the normal scores of parameters.

    Returns:
        The dimension of the draws.

    Raises:
        ValueError: see `uncertainty_dimension`.
    """
    if not distributions:
        raise ValueError(
            f"No parameter of '{sbml_path}' has a distribution: the uncertainty "
            f"of the fitted parameters comes from the adopted fits of the model."
        )
    index = {pid: k for k, pid in enumerate(distributions)}
    matrix = np.eye(len(index))
    seen: set[str] = set()
    for c in correlation:
        if c.kind != "correlation":
            raise ValueError(
                f"The correlation of {list(c.targets)} is a covariance, the draws "
                f"take a correlation of the normal scores."
            )
        shared = seen & set(c.targets)
        if shared:
            raise ValueError(
                f"The parameters {sorted(shared)} are in two correlations."
            )
        seen |= set(c.targets)
        positions = [(k, index[t]) for k, t in enumerate(c.targets) if t in index]
        for i, a in positions:
            for j, b in positions:
                if a != b:
                    matrix[a, b] = np.clip(float(c.matrix[i, j]), -1.0, 1.0)
    if not np.any(matrix != np.eye(len(index))):
        return lhs(distributions, draws, seed=seed, id=id)
    # the Spearman rank correlation of the normal scores, 6 / pi asin(r / 2)
    stats = core_module("stats")

    rank = np.asarray(stats.rank_correlation(matrix), dtype=float)
    np.fill_diagonal(rank, 1.0)
    return lhs(distributions, draws, seed=seed, id=id, correlation=rank)
