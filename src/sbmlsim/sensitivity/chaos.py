"""Polynomial chaos expansion of the output of a scan.

A polynomial chaos expansion writes an output of the model as a series of
polynomials of its inputs which are orthonormal under the distributions of
the inputs,

    y(u) = sum over alpha of c_alpha * Psi_alpha(u),

so the mean of the output is `c_0`, its variance is the sum of the squares of
the other coefficients, and the variance of every group of inputs is the sum
of the squares of the coefficients whose multi-index is supported exactly on
that group (Sudret 2008). The Sobol indices follow from the coefficients
without a single further simulation: the first order index of an input is the
share of the variance of the coefficients of that input alone, its total
index the share of every coefficient which reads it, and the interaction of
two inputs the share of the coefficients supported on the pair. The
expansion is also a surrogate: `PolynomialChaos.predict` evaluates it at any
point of the unit cube at the cost of a polynomial.

The points of a design of `sbmlsim.simulation.sampling` are the image of its
unit cube under the marginals of its targets (`Distribution.ppf`), and the
value of a target is a monotone function of the coordinate of its own
dimension alone, so an expansion in the coordinates of the unit cube has the
indices of the inputs, whatever their distributions. The basis is therefore
the one of the uniform distribution of the unit cube, the shifted Legendre
polynomials normalized to one, and the design of the analysis needs neither
a transform of the inputs nor a basis per marginal. The inputs must be
independent, which is what the share of a variance means, so a design with a
correlation is refused.

The basis of a degree `p` over `d` inputs has `(p + d)! / (p! d!)` terms,
which a regression needs more points than, so the basis is truncated: the
hyperbolic norm `q` drops the terms of many inputs at a high degree (Blatman
and Sudret 2010, `q = 1` is the full basis of the degree and `q = 0.5` keeps
about the terms of one and two inputs) and `max_interaction` caps the number
of inputs of a term. The degree is not given but chosen per element of the
observable from the corrected leave-one-out error (Chapelle, Vapnik and
Bengio 2002; Blatman and Sudret 2010), which needs no simulation beyond the
ones of the fit and which the result reports as the variable `<observable>.loo`
of every element, so a fit which the points do not support is visible rather
than silent. The expansions of the candidate degrees share the design matrix
and every element of every observable of a scan is fitted at once, on one
decomposition. The fit, the indices and the surrogate are the ones of
sbmlsim-core (`sbmlsim_core.chaos`, a QR of Householder in Rust), whose
coefficients agree with the ones of the QR of LAPACK which sbmlsim 0.56 took
to its rounding and are the same bits on every platform and in JavaScript.

References:
    Sudret B. Global sensitivity analysis using polynomial chaos expansions.
    Reliability Engineering & System Safety. 2008;93(7):964-979.

    Blatman G, Sudret B. An adaptive algorithm to build up sparse polynomial
    chaos expansions for stochastic finite element analysis. Probabilistic
    Engineering Mechanics. 2010;25(2):183-197.

    Chapelle O, Vapnik V, Bengio Y. Model selection for small sample
    regression. Machine Learning. 2002;48(1):231-241.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from sbmlsim.engine import core_module
from sbmlsim.result.scan import ScanResult
from sbmlsim.sensitivity.indices import (
    _assemble,
    _elements,
    _moved,
    _observables,
    _unit_points,
    _warn_failed,
    constant_tolerance,
    design_of,
)
from sbmlsim.sensitivity.result import PARAMETER, PARAMETER_2, SensitivityResult

logger = logging.getLogger(__name__)

#: the methods of a design a chaos expansion is fitted on: the samples of the
#: distributions of the targets, not the structured designs of `fast`,
#: `morris` or `local`, whose points lie on a curve, on trajectories or on a
#: star and carry no information about the rest of the input space
METHODS: frozenset[str] = frozenset({"random", "lhs", "sobol"})

#: the largest basis a fit builds, a guard against a degree of a high
#: dimension which no number of points supports; the `MAX_TERMS` of
#: `sbmlsim_core.chaos`
MAX_TERMS: int = 20000

#: the smallest number of points per term of the basis of a candidate degree,
#: below which the leave-one-out error of a fit is not informative; the
#: `POINTS_PER_TERM` of `sbmlsim_core.chaos`
POINTS_PER_TERM: float = 2.0

#: the truncations `choose_truncation` tries, in order: the exponent of the
#: hyperbolic truncation and the cap on the number of inputs of a term. The
#: exponent falls before the cap, so a basis keeps the interactions of a low
#: degree as long as the points support them; the last entry is the additive
#: basis, which `d * degree` terms large and which carries no interaction at
#: all, so the total indices it gives are its first order ones
TRUNCATIONS: tuple[tuple[float, int | None], ...] = (
    (1.0, None),
    (0.75, None),
    (0.5, None),
    (0.5, 2),
    (1.0, 1),
)


def expansion(
    d: int, degree: int, *, q: float = 1.0, max_interaction: int | None = None
) -> np.ndarray:
    """Get the multi-indices of a truncated basis.

    Args:
        d: the number of inputs.
        degree: the largest total degree, not negative.
        q: the exponent of the hyperbolic truncation, in `(0, 1]`; a term is
            kept when `(sum alpha_i**q)**(1/q) <= degree`, so `1` keeps every
            term of the degree.
        max_interaction: the largest number of inputs of a term, every number
            by default.

    Returns:
        The multi-indices, a row per term, ordered by their total degree and
        then by the inputs they read; the first row is the constant term.

    Raises:
        ValueError: if the arguments are out of range or the basis is larger
            than `MAX_TERMS`.
    """
    return core_module("chaos").expansion(
        d, degree, q=q, max_interaction=max_interaction
    )


def least_points(d: int, degree: int) -> int:
    """Get the fewest points which support a truncation of the basis of a degree.

    The smallest truncation of `TRUNCATIONS` is the additive basis, which
    `choose_truncation` takes when a sample supports no larger one; it needs
    `POINTS_PER_TERM` points per term.

    Args:
        d: the number of inputs, at least 1.
        degree: the largest total degree of the basis, not negative.

    Returns:
        The number of points of the smallest sample `choose_truncation` accepts.
    """
    terms = len(expansion(d, degree, q=TRUNCATIONS[-1][0], max_interaction=1))
    return math.ceil(terms * POINTS_PER_TERM)


def choose_truncation(d: int, n: int, degree: int) -> tuple[float, int | None]:
    """Choose a truncation of the basis of a degree which `n` points support.

    The full basis of a degree over many inputs is larger than any sample: the
    one of the degree 5 over 22 inputs has 80730 terms, more than `MAX_TERMS`,
    and even the `n (d + 2)` points of a Saltelli design of the same inputs
    would not support it. The truncations of `TRUNCATIONS` are tried in order
    and the first whose basis has at most `n / POINTS_PER_TERM` terms is
    taken, so a sample which supports the interactions keeps them and one
    which does not falls back to the additive basis rather than failing.

    Args:
        d: the number of inputs, at least 1.
        n: the number of points of the sample, at least 1.
        degree: the largest total degree of the basis, not negative.

    Returns:
        The exponent of the hyperbolic truncation and the cap on the
        interaction, for `expansion`, `fit_chaos` or `pce`.

    Raises:
        ValueError: if the arguments are out of range, or no truncation is
            supported, i.e. the additive basis of the degree over the inputs
            needs more points than the sample has.
    """
    if d < 1:
        raise ValueError(f"The basis needs at least one input, not {d}.")
    if n < 1:
        raise ValueError(f"The sample needs at least one point, not {n}.")
    if degree < 0:
        raise ValueError(f"The degree must not be negative, not {degree}.")
    budget = int(n // POINTS_PER_TERM)
    for q, max_interaction in TRUNCATIONS:
        try:
            terms = len(expansion(d, degree, q=q, max_interaction=max_interaction))
        except ValueError:
            # the arguments are checked above, so the basis is larger than
            # `MAX_TERMS`: it is larger than every budget as well
            continue
        if terms <= budget:
            return q, max_interaction
    raise ValueError(
        f"No truncation of the basis of the degree {degree} over {d} inputs is "
        f"supported by {n} points: the smallest, the additive basis, needs "
        f"{least_points(d, degree)} points. Lower the degree or sample more points."
    )


def design_matrix(u: np.ndarray, multi_indices: np.ndarray) -> np.ndarray:
    """Evaluate the basis at the points.

    The terms are products of the orthonormal shifted Legendre polynomials of
    the unit interval, `sqrt(2k + 1) P_k(2u - 1)`.

    Args:
        u: the points, a row per point and a column per input.
        multi_indices: the multi-indices of the basis, a row per term.

    Returns:
        The values of the terms, a row per point and a column per term.

    Raises:
        ValueError: if the points and the multi-indices have different numbers
            of inputs.
    """
    return core_module("chaos").design_matrix(u, multi_indices)


def supported(n: int, terms: int) -> bool:
    """Get whether `n` points support a basis of `terms` terms.

    Args:
        n: the points.
        terms: the terms of the basis.

    Returns:
        Whether the basis has `POINTS_PER_TERM` points per term and leaves a
        degree of freedom for the correction of the leave-one-out error, the
        rule of the candidate degrees of the fit of sbmlsim-core
        (`sbmlsim_core.chaos.supported`).
    """
    return bool(core_module("chaos").supported(n, terms))


@dataclass(frozen=True)
class PolynomialChaos:
    """A polynomial chaos expansion of the elements of an output.

    The expansion of every element shares the basis `multi_indices`, in which
    the coefficients of the terms above the degree of an element are zero, so
    `coefficients` is one array whatever the degrees are. The indices and the
    moments are the ones sbmlsim-core reads off the coefficients of its fit.

    Attributes:
        parameters: the inputs, in the order of the columns of the
            multi-indices.
        multi_indices: the multi-indices of the basis, a row per term.
        coefficients: the coefficients over `(term, element)`.
        loo: the corrected leave-one-out error of every element, the share of
            the variance of its values the expansion does not predict.
        degree: the total degree of the basis of every element.
        indices: the indices and moments of the fit of sbmlsim-core,
            `first_order`, `total_order`, `second_order`, `mean` and
            `variance`.
    """

    parameters: tuple[str, ...]
    multi_indices: np.ndarray
    coefficients: np.ndarray
    loo: np.ndarray
    degree: np.ndarray
    indices: Mapping[str, np.ndarray] = field(repr=False, compare=False)

    @staticmethod
    def of(fit: Mapping[str, Any]) -> PolynomialChaos:
        """Get the expansion of a fit of `sbmlsim_core.chaos.fit`.

        Args:
            fit: the answer of the fit.

        Returns:
            The expansion.
        """
        keys = ("first_order", "total_order", "second_order", "mean", "variance")
        return PolynomialChaos(
            parameters=tuple(str(p) for p in fit["parameters"]),
            multi_indices=np.asarray(fit["multi_indices"]),
            coefficients=np.asarray(fit["coefficients"], dtype=float),
            loo=np.asarray(fit["loo"], dtype=float),
            degree=np.asarray(fit["degree"]),
            indices={key: np.asarray(fit[key], dtype=float) for key in keys},
        )

    @property
    def d(self) -> int:
        """Get the number of inputs."""
        return len(self.parameters)

    @property
    def mean(self) -> np.ndarray:
        """Get the mean of every element, the coefficient of the constant term."""
        return self.indices["mean"].copy()

    @property
    def variance(self) -> np.ndarray:
        """Get the variance of every element, the squares of the other coefficients."""
        return self.indices["variance"].copy()

    def first_order(self) -> np.ndarray:
        """Get the first order index of every input, over `(input, element)`.

        The share of the variance of the terms of the input alone, 0 of an
        element without variance.
        """
        return self.indices["first_order"].copy()

    def total_order(self) -> np.ndarray:
        """Get the total index of every input, over `(input, element)`.

        The share of the variance of every term which reads the input, 0 of an
        element without variance.
        """
        return self.indices["total_order"].copy()

    def second_order(self) -> np.ndarray:
        """Get the interaction of every pair of inputs.

        Returns:
            The indices over `(input, input, element)`, the pairs `i < j` and
            `NaN` on and below the diagonal, as the second order indices of a
            Sobol analysis.
        """
        return self.indices["second_order"].copy()

    def predict(self, u: np.ndarray) -> np.ndarray:
        """Evaluate the expansion of every element at points of the unit cube.

        Args:
            u: the points, a row per point and a column per input.

        Returns:
            The values, a row per point and a column per element.
        """
        return core_module("chaos").predict(u, self.multi_indices, self.coefficients)


def fit_chaos(
    u: np.ndarray,
    y: np.ndarray,
    *,
    degree: int = 5,
    q: float = 1.0,
    max_interaction: int | None = None,
    parameters: Sequence[str] | None = None,
) -> PolynomialChaos:
    """Fit a chaos expansion of every element of an output on the unit cube.

    The candidate degrees are `1..degree`; every element keeps the one of the
    smallest corrected leave-one-out error, the bases of the candidates being
    the prefixes of the basis of `degree`, which are ordered by their total
    degree, so one QR decomposition of the design matrix of the largest
    candidate the points support serves every candidate and every element.
    The fit is the one of sbmlsim-core (`sbmlsim_core.chaos.fit`, a QR of
    Householder), whose coefficients agree with the ones of the QR of LAPACK
    to its rounding and are the same bits on every platform.

    Args:
        u: the points of the unit cube, a row per point and a column per input.
        y: the values, a row per point and a column per element.
        degree: the largest total degree of the basis.
        q: the exponent of the hyperbolic truncation, see `expansion`.
        max_interaction: the largest number of inputs of a term.
        parameters: the names of the inputs, `x0..xd-1` by default.

    Returns:
        The expansion.

    Raises:
        ValueError: if the points and the values do not match, or no candidate
            degree is supported by the points (`POINTS_PER_TERM` points per
            term of its basis).
    """
    return PolynomialChaos.of(
        core_module("chaos").fit(
            u,
            y,
            degree=degree,
            q=q,
            max_interaction=max_interaction,
            parameters=None if parameters is None else [str(p) for p in parameters],
        )
    )


def pce(
    result: ScanResult,
    *,
    observables: Sequence[str] | None = None,
    degree: int = 5,
    q: float = 1.0,
    max_interaction: int | None = None,
    second_order: bool = False,
    dim: str | None = None,
    tolerance: float | None = None,
) -> SensitivityResult:
    """Get the Sobol indices of a scan from a polynomial chaos expansion.

    The expansion of every element of every observable is fitted on the points
    of the design of the scan, see the module; the indices are the shares of
    the variance of its coefficients and need no simulation of their own, so
    one sample of a few hundred points gives the first order and total indices
    which a Sobol analysis needs `n * (d + 2)` simulations for.

    The variables of the result are `S1`, `ST` and, with `second_order`, `S2`,
    the quality of the fit of every element (`loo`, the corrected
    leave-one-out error, and `degree`, the total degree of its basis) and the
    mean and standard deviation of the expansion (`mean`, `sd`, in the unit of
    the observable). An element whose values are constant has zero indices and
    no fit, an element of a failed point has none (`NaN`).

    Args:
        result: the result of a scan over a design of `METHODS` without a
            correlation.
        observables: the observables, every one of the result by default.
        degree: the largest total degree of the basis.
        q: the exponent of the hyperbolic truncation, see `expansion`.
        max_interaction: the largest number of inputs of a term.
        second_order: whether to compute the interaction of every pair.
        dim: the dimension of the design, the only one of a design by default.
        tolerance: the tolerance of a constant element, see
            `constant_tolerance`.

    Returns:
        The sensitivity result.

    Raises:
        ValueError: if the scan has no such design, the design has a
            correlation, or no degree is supported by the points.
    """
    return next(
        _pce_groups(
            [result],
            observables=observables,
            degree=degree,
            q=q,
            max_interaction=max_interaction,
            second_order=second_order,
            dim=dim,
            tolerance=tolerance,
        )
    )


@dataclass
class _ChaosGroup:
    """The columns of one scan and the layout to restore after a joint fit."""

    result: ScanResult
    dim: str
    parameters: list[str]
    cube: np.ndarray
    fitted: list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]]
    shapes: list[tuple[str, list[str], tuple[int, ...]]]
    options: dict[str, Any]


def _prepare_group(
    result: ScanResult,
    observables: Sequence[str] | None,
    dim: str | None,
    tolerance: float | None,
    degree: int,
    q: float,
    max_interaction: int | None,
    second_order: bool,
) -> _ChaosGroup:
    """Filter failed and constant columns independently for each scan."""
    tolerance = constant_tolerance(result, tolerance)
    dim, design = design_of(result, set(METHODS), dim)
    if design.options.get("correlation") is not None:
        raise ValueError(
            f"The design of the dimension '{dim}' has a correlation; the share of a "
            f"variance is the one of independent inputs, so an expansion needs a "
            f"design without one."
        )
    parameters, cube = _unit_points(result, dim, design)
    d = len(parameters)
    pairs = ["S2"] if second_order else []
    failed = 0
    order = np.argsort(np.asarray(result.ds[dim].values))
    # the points and the basis are those of every observable, so the elements
    # of every observable are fitted together, on one decomposition of the
    # design matrix: the expansions of the elements do not depend on each other
    fitted: list[tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]] = []
    shapes: list[tuple[str, list[str], tuple[int, ...]]] = []
    for name in _observables(result, observables):
        values, others = _moved(result, name, dim)
        flat = values[order].reshape(values.shape[0], -1)
        out: dict[str, np.ndarray] = {
            key: np.full((d, flat.shape[1]), np.nan) for key in ("S1", "ST")
        }
        out.update({key: np.full((d, d, flat.shape[1]), np.nan) for key in pairs})
        out.update(
            {
                key: np.full(flat.shape[1], np.nan)
                for key in ("loo", "degree", "mean", "sd")
            }
        )
        usable, varying = _elements(flat, tolerance)
        failed += int(flat.shape[1] - usable.size)
        constant = usable[~varying]
        for key in ("S1", "ST", *pairs, "loo", "sd"):
            out[key][..., constant] = 0.0
        out["degree"][constant] = 0
        out["mean"][constant] = flat[0, constant]
        estimated = usable[varying]
        fitted.append((out, estimated, flat[:, estimated]))
        shapes.append((name, others, values.shape[1:]))
    _warn_failed(failed)
    options = {
        **design.options,
        "degree": degree,
        "q": q,
        "max_interaction": max_interaction,
        "second_order": second_order,
        "tolerance": tolerance,
    }
    return _ChaosGroup(result, dim, parameters, cube, fitted, shapes, options)


def _fit_groups(groups: Sequence[_ChaosGroup]) -> None:
    """Fit the varying columns on a common design with one native QR."""
    first = groups[0]
    fitted = [entry for group in groups for entry in group.fitted]
    columns = [block for _, _, block in fitted]
    if sum(block.shape[1] for block in columns):
        chaos = fit_chaos(
            first.cube,
            np.concatenate(columns, axis=1),
            degree=first.options["degree"],
            q=first.options["q"],
            max_interaction=first.options["max_interaction"],
            parameters=first.parameters,
        )
        # The core refuses a fit whose every column has non-finite error.
        # An adjacent group's finite columns must not hide that refusal.
        if len(groups) > 1 and not np.isfinite(chaos.loo).all():
            for group in groups:
                _fit_groups([group])
            return
        found = {
            "S1": chaos.first_order(),
            "ST": chaos.total_order(),
            "loo": chaos.loo,
            "degree": chaos.degree,
            "mean": chaos.mean,
            "sd": np.sqrt(chaos.variance),
        }
        if first.options["second_order"]:
            found["S2"] = chaos.second_order()
        start = 0
        for out, estimated, block in fitted:
            part = slice(start, start + block.shape[1])
            start = part.stop
            for key, array in found.items():
                out[key][..., estimated] = array[..., part]


def _group_result(group: _ChaosGroup) -> SensitivityResult:
    """Restore one group's units, axes and observable names."""
    result = group.result
    pairs = ["S2"] if group.options["second_order"] else []
    indices: dict[str, tuple[list[str], np.ndarray]] = {}
    units: dict[str, str] = {}
    for (name, others, shape), (out, _, _) in zip(
        group.shapes, group.fitted, strict=True
    ):
        unit = result.units.get(name, "")
        for key in ("S1", "ST", *pairs):
            lead = [PARAMETER, PARAMETER_2] if key in pairs else [PARAMETER]
            array = out[key]
            reshaped = array.reshape(array.shape[: len(lead)] + shape)
            indices[f"{name}.{key}"] = ([*lead, *others], reshaped)
            units[f"{name}.{key}"] = "dimensionless"
        for key in ("loo", "degree", "mean", "sd"):
            indices[f"{name}.{key}"] = (others, out[key].reshape(shape))
            units[f"{name}.{key}"] = unit if key in ("mean", "sd") else "dimensionless"
    return _assemble(
        result, group.dim, "pce", group.options, group.parameters, indices, units
    )


def _pce_groups(
    results: Iterable[ScanResult],
    *,
    degree: int,
    q: float,
    max_interaction: int | None,
    second_order: bool,
    observables: Sequence[str] | None = None,
    dim: str | None = None,
    tolerance: float | None = None,
) -> Iterator[SensitivityResult]:
    """Share a QR between consecutive compatible groups, in output order.

    All columns passed to the fit have every design row. The rank, basis
    and QR depend only on the ordered unit points and parameter names. A
    scalar fit uses the core's pairwise sums, so leave it on its own.
    """
    pending: list[_ChaosGroup] = []
    size = 0

    def flush() -> Iterator[SensitivityResult]:
        if pending:
            _fit_groups(pending)
            yield from map(_group_result, pending)
            pending.clear()

    for result in results:
        group = _prepare_group(
            result,
            observables,
            dim,
            tolerance,
            degree,
            q,
            max_interaction,
            second_order,
        )
        count = sum(block.shape[1] for _, _, block in group.fitted)
        # Bound retained scans and their fit input when an analysis has many
        # groups. One very large group still fits exactly as it did on its own.
        extra = (
            result.ds.nbytes
            + group.cube.nbytes
            + sum(
                block.nbytes + selected.nbytes + sum(v.nbytes for v in out.values())
                for out, selected, block in group.fitted
            )
        )
        if pending and (
            size + extra > 64 * 1024**2
            or count == 1
            or pending[0].parameters != group.parameters
            or not np.array_equal(pending[0].cube, group.cube)
        ):
            yield from flush()
            size = 0
        pending.append(group)
        size += extra
        if count == 1:
            yield from flush()
            size = 0
    yield from flush()
