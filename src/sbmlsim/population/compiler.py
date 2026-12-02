"""The compiler of a population: distribution objects to formulas of scores.

A population panel draws its virtual subjects from the distribution objects of
`sbmlsim.population.distributions`. The compiler writes every drawn quantity
as a formula of the math of PEtab over the knobs, the flags `known_<knob>` of
the optional knobs (1 or 0) and independent standard normal scores
`score_<k>`, so that whoever evaluates the formulas (numpy here, the engine
from the initial assignments of an SBML, the host of the browser) needs the
scores and no sampler:

- a `Normal` is `mean + sd*score_k`, a `LogNormal` `scale*exp(s*score_k)`;
- a `MultivariateNormal` is `mean_c[i] + sum_j L_c[i][j]*score_j` per class
  `c` of its lookup, `L_c` the Cholesky factor of the covariance of the class,
  selected by `piecewise` over the edges of the knob (`<=` each edge in order,
  the last class the otherwise);
- a `Measured` quantity whose optional knob is known is
  `value*(1 + cv*score_m)`; the other coordinates of its multivariate normal
  are drawn from the conditional normal given the measured ones, compiled per
  subset of measured coordinates and per class, `mu_u + B (x_m - mu_m) +
  L_cond z_u` with `B = S_um S_mm^-1` and `L_cond` the Cholesky factor of
  `S_uu - B S_mu`. The measured value `x_m` is written out as its expression
  of knobs and scores and not as the name of its draw, so no draw reads
  another one and the initial assignments of the draws form no cycle.

The scores are numbered in the order of the draws (one per univariate draw,
one per coordinate of a multivariate normal in the order of its names), then
one per `Measured` in its order. Every number is written as `repr(float)`, so
a formula carries the double. numpy is used here at compile time only, the
formulas are evaluated with `sbmlsim.simulator.formula.compile_formula`.
"""

import functools
import itertools
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from types import MappingProxyType
from typing import Any, Literal, Protocol

import numpy as np

from sbmlsim.population.distributions import (
    KNOWN_SYMBOL,
    SCORE_SYMBOL,
    Draw,
    LogNormal,
    Lookup,
    Measured,
    MultivariateNormal,
    MvnTable,
    Normal,
    Parameter,
)
from sbmlsim.simulator.formula import CompiledFormula, compile_formula

_SCORE_PREFIX = SCORE_SYMBOL.removesuffix("{}")
_KNOWN_PREFIX = KNOWN_SYMBOL.removesuffix("{}")


class KnobLike(Protocol):
    """The parts of a knob the compiler reads, e.g. `sbmlsim.panel.Knob`."""

    @property
    def id(self) -> str:
        """The id of the knob."""
        ...

    @property
    def default(self) -> float:
        """The default value of the knob, also the value of an unknown one."""
        ...

    @property
    def optional(self) -> bool:
        """Whether the knob may be unknown."""
        ...


@dataclass(frozen=True)
class ScoreUse:
    """The use of one score of a compiled population.

    Attributes:
        index: the index `k` of the score `score_<k>`.
        draw: the name of the draw it feeds.
        role: `draw` for a univariate draw, `coordinate` for a coordinate of a
            multivariate normal and `measured` for the error of a measured
            quantity.
    """

    index: int
    draw: str
    role: Literal["draw", "coordinate", "measured"]


@dataclass(frozen=True)
class CompiledPopulation:
    """A population compiled to formulas of knobs, flags and scores.

    It is not hashable, its mappings are read-only views: cache it by an
    attribute (e.g. on its panel) and hash its `payload()`.

    Attributes:
        scores: the number `k` of scores of a subject.
        layout: the use of every score, in the order of the indices.
        draws: the formula of every draw by its name, of the math of PEtab over
            the knob ids, the flags `known_<id>` and the scores `score_<k>`;
            a formula reads no draw, so the order is the one of the
            declaration.
        targets: the formulas of the targets of the model, as declared.
        optional: the optional knobs whose flag a formula reads, in the order
            of the knobs.
        model_symbols: the identifiers of the target formulas which are no
            knob, flag or draw, the constant parameters of the model the
            service checks.
        defaults: the default of every knob by its id, the value of an unknown
            optional knob.
        required: the knobs which are not optional, in the order of the knobs.
    """

    scores: int
    layout: tuple[ScoreUse, ...]
    draws: Mapping[str, str]
    targets: Mapping[str, str]
    optional: tuple[str, ...]
    model_symbols: frozenset[str]
    defaults: Mapping[str, float]
    required: tuple[str, ...]

    def payload(self) -> dict[str, Any]:
        """Get the JSON of the compiled population, part of the spec hash.

        Returns:
            The scores, the layout, the draws, the targets, the optional
            knobs, the sorted model symbols, the defaults of the knobs and the
            required knobs.
        """
        return {
            "scores": self.scores,
            "layout": [asdict(use) for use in self.layout],
            "draws": dict(self.draws),
            "targets": dict(self.targets),
            "optional": list(self.optional),
            "model_symbols": sorted(self.model_symbols),
            "defaults": dict(self.defaults),
            "required": list(self.required),
        }


def _number(value: float) -> str:
    """Write a number as the text of its double, a negative one in parentheses."""
    text = repr(float(value))
    return f"({text})" if text.startswith("-") else text


def _parameter(value: Parameter) -> str:
    """Write a parameter, a number or a formula in parentheses."""
    return _number(value) if isinstance(value, float | int) else f"({value})"


def _score(index: int) -> str:
    """Get the symbol of a score."""
    return SCORE_SYMBOL.format(index)


def _known(knob: str) -> str:
    """Get the symbol of the flag of an optional knob."""
    return KNOWN_SYMBOL.format(knob)


def _sum(first: float, terms: Sequence[tuple[float, str]]) -> str:
    """Write `first + c_1*t_1 + c_2*t_2 + ...`, added from the left."""
    return _number(first) + "".join(f" + {_number(c)}*{t}" for c, t in terms)


def _piecewise(pieces: Sequence[tuple[str, str]], otherwise: str) -> str:
    """Write `piecewise(v_1, c_1, ..., otherwise)`, the otherwise alone without pieces."""
    if not pieces:
        return otherwise
    parts = [part for piece in pieces for part in piece]
    return f"piecewise({', '.join([*parts, otherwise])})"


def _symbols(formula: str, what: str) -> tuple[str, ...]:
    """Get the identifiers a formula reads.

    Args:
        formula: the formula.
        what: the part the formula belongs to, for the message.

    Returns:
        The identifiers, sorted.

    Raises:
        ValueError: naming the part, for a formula which is no math.
    """
    try:
        return _compiled(formula).symbols
    except ValueError as err:
        raise ValueError(f"The formula of {what} is not valid: {err}") from err


@functools.lru_cache(maxsize=256)
def _compiled(formula: str) -> CompiledFormula:
    """Compile a formula once per process."""
    return compile_formula(formula)


def _check_knobs_only(formula: str, what: str, knobs: Mapping[str, KnobLike]) -> None:
    """Check that a formula reads knobs only.

    Raises:
        ValueError: naming the part and the symbols which are no knobs.
    """
    others = [s for s in _symbols(formula, what) if s not in knobs]
    if others:
        raise ValueError(
            f"The formula '{formula}' of {what} reads {others}, which are no "
            "knobs: a parameter of a draw reads knobs and numbers only."
        )


def _cholesky(covariance: np.ndarray, what: str) -> np.ndarray:
    """Get the lower Cholesky factor of a covariance.

    Raises:
        ValueError: naming the covariance, if it is not positive definite.
    """
    try:
        return np.linalg.cholesky(covariance)
    except np.linalg.LinAlgError as err:
        raise ValueError(f"The covariance of {what} is not positive definite.") from err


@dataclass(frozen=True)
class _MeasuredUse:
    """A measured quantity resolved: its expression and its optional knob."""

    expression: str
    knob: str


@dataclass(frozen=True, eq=False)
class _Class:
    """One table of a multivariate normal with its Cholesky factor."""

    mean: np.ndarray
    covariance: np.ndarray
    factor: np.ndarray
    what: str


def _classes(mvn: MultivariateNormal) -> list[_Class]:
    """Get the tables of a multivariate normal with their factors.

    Raises:
        ValueError: naming the table and its class, for a covariance which is
            not positive definite.
    """
    name = f"the multivariate normal of {mvn.names}"
    tables: tuple[MvnTable, ...]
    if mvn.by is None:
        assert mvn.table is not None
        tables, labels = (mvn.table,), ["the table"]
    else:
        tables, labels = mvn.by.tables, _class_labels(mvn.by)
    classes = []
    for table, label in zip(tables, labels, strict=True):
        covariance = np.array(table.covariance, dtype=float)
        what = f"{label} of {name}"
        classes.append(
            _Class(
                mean=np.array(table.mean, dtype=float),
                covariance=covariance,
                factor=_cholesky(covariance, what),
                what=what,
            )
        )
    return classes


def _class_labels(lookup: Lookup) -> list[str]:
    """Describe the classes of a lookup, e.g. `the class 40.0 < age <= 65.0`."""
    knob, edges = lookup.knob, [repr(e) for e in lookup.edges]
    if not edges:
        return ["the table of the class 0"]
    bounds = [f"{knob} <= {edges[0]}"]
    bounds += [f"{a} < {knob} <= {b}" for a, b in itertools.pairwise(edges)]
    bounds.append(f"{knob} > {edges[-1]}")
    return [f"the table of the class {i} ({b})" for i, b in enumerate(bounds)]


def _by_class(
    mvn: MultivariateNormal, classes: list[_Class], formula: Callable[[_Class], str]
) -> str:
    """Write a formula per class, selected by the classes of the lookup."""
    values = [formula(c) for c in classes]
    if mvn.by is None:
        return values[0]
    knob = mvn.by.knob
    pieces = [
        (v, f"{knob} <= {_number(e)}")
        for v, e in zip(values, mvn.by.edges, strict=False)
    ]
    return _piecewise(pieces, values[-1])


def _conditional(
    c: _Class, u: list[int], m: list[int]
) -> tuple[np.ndarray, np.ndarray]:
    """Get the regression and the factor of the conditional normal of a class.

    Args:
        c: the class.
        u: the indices of the unmeasured coordinates.
        m: the indices of the measured coordinates.

    Returns:
        `B = S_um S_mm^-1` and the Cholesky factor of `S_uu - B S_mu`.

    Raises:
        ValueError: naming the class and the measured coordinates, for a
            conditional covariance which is not positive definite.
    """
    s = c.covariance
    regression = np.linalg.solve(s[np.ix_(m, m)], s[np.ix_(m, u)]).T
    conditional = s[np.ix_(u, u)] - regression @ s[np.ix_(m, u)]
    factor = _cholesky(conditional, f"{c.what} given the coordinates {m}")
    return regression, factor


def _subsets(measured: Sequence[int]) -> list[tuple[int, ...]]:
    """Get the non-empty subsets of the measured coordinates, the largest first."""
    return [
        subset
        for size in range(len(measured), 0, -1)
        for subset in itertools.combinations(measured, size)
    ]


def _compile_mvn(
    mvn: MultivariateNormal,
    first: int,
    measured: Mapping[str, _MeasuredUse],
) -> dict[str, str]:
    """Compile the coordinates of a multivariate normal.

    Args:
        mvn: the multivariate normal.
        first: the index of the score of its first coordinate.
        measured: the measured quantities by their names.

    Returns:
        The formula of every coordinate in the order of its names.
    """
    classes = _classes(mvn)
    names = mvn.names
    known = [i for i, name in enumerate(names) if name in measured]
    cache: dict[tuple[int, tuple[int, ...]], tuple[np.ndarray, np.ndarray]] = {}

    def unconditional(i: int) -> Callable[[_Class], str]:
        def formula(c: _Class) -> str:
            terms = [(c.factor[i, j], _score(first + j)) for j in range(i + 1)]
            return _sum(c.mean[i], terms)

        return formula

    def given(i: int, subset: tuple[int, ...]) -> Callable[[_Class], str]:
        m = list(subset)
        u = [j for j in range(len(names)) if j not in subset]
        a = u.index(i)

        def formula(c: _Class) -> str:
            key = (classes.index(c), subset)
            if key not in cache:
                cache[key] = _conditional(c, u, m)
            regression, factor = cache[key]
            terms = [
                (
                    regression[a, b],
                    f"({measured[names[j]].expression} - {_number(c.mean[j])})",
                )
                for b, j in enumerate(m)
            ]
            terms += [(factor[a, d], _score(first + u[d])) for d in range(a + 1)]
            return _sum(c.mean[i], terms)

        return formula

    formulas = {}
    for i, name in enumerate(names):
        pieces = []
        if name in measured:
            use = measured[name]
            pieces.append((use.expression, f"{_known(use.knob)} == 1"))
        for subset in _subsets([j for j in known if j != i]):
            condition = " && ".join(
                f"{_known(measured[names[j]].knob)} == 1" for j in subset
            )
            pieces.append((_by_class(mvn, classes, given(i, subset)), condition))
        formulas[name] = _piecewise(pieces, _by_class(mvn, classes, unconditional(i)))
    return formulas


def compile_population(
    knobs: Sequence[KnobLike],
    draws: Sequence[Draw],
    measured: Sequence[Measured],
    targets: Mapping[str, str],
) -> CompiledPopulation:
    """Compile a population to formulas of knobs, flags and scores.

    Args:
        knobs: the knobs of the panel.
        draws: the draws, univariate and multivariate.
        measured: the measured quantities, each of a drawn quantity.
        targets: the formulas of the targets of the model, over knobs, flags
            of optional knobs, draws, numbers and constant parameters of the
            model.

    Returns:
        The compiled population, see the module.

    Raises:
        ValueError: naming the part, for a knob id which takes a reserved
            prefix (`known_` or `score_`), a draw name which is a knob id or
            given twice, a parameter of a draw which reads another symbol than
            a knob, a lookup of an unknown knob, a covariance which is not
            positive definite, a measured quantity of an unknown draw or given
            twice or whose value does not read exactly one optional knob and
            knobs only, and a target which is no math or reads a score or the
            flag of a knob which is not optional.
    """
    by_id = {k.id: k for k in knobs}
    for knob in by_id:
        if knob.startswith((_SCORE_PREFIX, _KNOWN_PREFIX)):
            raise ValueError(
                f"The knob '{knob}' takes a reserved symbol: `{SCORE_SYMBOL}` and "
                f"`{KNOWN_SYMBOL}` belong to the compiled population."
            )
    names: list[str] = []
    for draw in draws:
        for name in (
            draw.names if isinstance(draw, MultivariateNormal) else (draw.name,)
        ):
            if name in by_id:
                raise ValueError(f"The draw '{name}' takes the id of a knob.")
            if name in names:
                raise ValueError(f"The draw '{name}' is declared twice.")
            names.append(name)

    # the scores: the draws and coordinates, then the measured quantities
    layout: list[ScoreUse] = []
    for draw in draws:
        if isinstance(draw, MultivariateNormal):
            for name in draw.names:
                layout.append(ScoreUse(len(layout), name, "coordinate"))
        else:
            layout.append(ScoreUse(len(layout), draw.name, "draw"))

    uses: dict[str, _MeasuredUse] = {}
    for m in measured:
        what = f"the measured value of '{m.name}'"
        if m.name not in names:
            raise ValueError(f"The measured '{m.name}' is no draw.")
        if m.name in uses:
            raise ValueError(f"The draw '{m.name}' is measured twice.")
        symbols = _symbols(m.value, what)
        others = [s for s in symbols if s not in by_id]
        optional = [s for s in symbols if s in by_id and by_id[s].optional]
        if others or len(optional) != 1:
            raise ValueError(
                f"The value '{m.value}' of the measured '{m.name}' must read "
                f"knobs only and exactly one optional knob, it reads {list(symbols)}."
            )
        index = len(layout)
        layout.append(ScoreUse(index, m.name, "measured"))
        expression = f"({m.value})*(1 + {_number(m.cv)}*{_score(index)})"
        uses[m.name] = _MeasuredUse(expression, optional[0])

    formulas: dict[str, str] = {}
    first = 0
    for draw in draws:
        if isinstance(draw, MultivariateNormal):
            if draw.by is not None and draw.by.knob not in by_id:
                raise ValueError(
                    f"The lookup of the multivariate normal of {draw.names} reads "
                    f"'{draw.by.knob}', which is no knob."
                )
            formulas.update(_compile_mvn(draw, first, uses))
            first += len(draw.names)
            continue
        formulas[draw.name] = _compile_univariate(draw, first, uses, by_id)
        first += 1

    flags = {u.knob for u in uses.values()}
    model_symbols: set[str] = set()
    for target, formula in targets.items():
        for symbol in _symbols(formula, f"the target '{target}'"):
            if symbol in by_id or symbol in formulas:
                continue
            knob = symbol.removeprefix(_KNOWN_PREFIX)
            if (
                symbol.startswith(_KNOWN_PREFIX)
                and knob in by_id
                and by_id[knob].optional
            ):
                flags.add(knob)
            elif symbol.startswith(_KNOWN_PREFIX) and knob in by_id:
                raise ValueError(
                    f"The target '{target}' reads '{symbol}', but the knob "
                    f"'{knob}' is not optional: only an optional knob has a flag."
                )
            elif symbol.startswith((_SCORE_PREFIX, _KNOWN_PREFIX)):
                raise ValueError(
                    f"The target '{target}' reads '{symbol}': the symbols "
                    f"`{SCORE_SYMBOL}` and `{KNOWN_SYMBOL}` are reserved, a target "
                    "reads the draws and the flags `known_<id>` of optional knobs."
                )
            else:
                model_symbols.add(symbol)

    return CompiledPopulation(
        scores=len(layout),
        layout=tuple(layout),
        draws=MappingProxyType(formulas),
        targets=MappingProxyType(dict(targets)),
        optional=tuple(k.id for k in knobs if k.id in flags),
        model_symbols=frozenset(model_symbols),
        defaults=MappingProxyType({k.id: float(k.default) for k in knobs}),
        required=tuple(k.id for k in knobs if not k.optional),
    )


def _compile_univariate(
    draw: Normal | LogNormal,
    index: int,
    measured: Mapping[str, _MeasuredUse],
    knobs: Mapping[str, KnobLike],
) -> str:
    """Compile a univariate draw, measured or not.

    Args:
        draw: the draw.
        index: the index of its score.
        measured: the measured quantities by their names.
        knobs: the knobs by their ids.

    Returns:
        The formula of the draw.
    """
    parameters = (
        {"mean": draw.mean, "sd": draw.sd}
        if isinstance(draw, Normal)
        else {"s": draw.s, "scale": draw.scale}
    )
    for key, value in parameters.items():
        if isinstance(value, str):
            _check_knobs_only(value, f"the parameter '{key}' of '{draw.name}'", knobs)
    if isinstance(draw, Normal):
        formula = f"{_parameter(draw.mean)} + {_parameter(draw.sd)}*{_score(index)}"
    else:
        formula = f"{_parameter(draw.scale)}*exp({_parameter(draw.s)}*{_score(index)})"
    if draw.name not in measured:
        return formula
    use = measured[draw.name]
    return _piecewise([(use.expression, f"{_known(use.knob)} == 1")], formula)


def evaluate_population(
    compiled: CompiledPopulation,
    knobs: Mapping[str, float | None],
    scores: np.ndarray,
) -> dict[str, np.ndarray]:
    """Evaluate the draws of a compiled population with numpy.

    The Python reference of the formulas: an optional knob which is `None` or
    left out is unknown, its flag 0 and its value its default; a knob with a
    value has the flag 1. A required knob left out takes its default, and
    `None` is refused for it.

    Args:
        compiled: the compiled population.
        knobs: the values of the knobs by their ids.
        scores: the scores of the subjects, `(n, k)`.

    Returns:
        The `n` values of every draw by its name.

    Raises:
        ValueError: for scores of another shape, a value of no knob or `None`
            for a required knob.
    """
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 2 or scores.shape[1] != compiled.scores:
        raise ValueError(
            f"The scores have the shape {scores.shape}, the population needs "
            f"(n, {compiled.scores})."
        )
    unknown = [k for k in knobs if k not in compiled.defaults]
    if unknown:
        raise ValueError(f"The values of {unknown} are of no knob of the population.")
    for knob in compiled.required:
        if knob in knobs and knobs[knob] is None:
            raise ValueError(
                f"The knob '{knob}' is not optional, its value must not be None."
            )
    n = scores.shape[0]
    values: dict[str, Any] = {}
    for knob, default in compiled.defaults.items():
        value = knobs.get(knob)
        values[knob] = np.float64(default if value is None else value)
        values[_known(knob)] = np.float64(0.0 if value is None else 1.0)
    for use in compiled.layout:
        values[_score(use.index)] = scores[:, use.index]
    return {
        name: (f := _compiled(formula)).evaluate_array(
            [values[s] for s in f.symbols], n
        )
        for name, formula in compiled.draws.items()
    }
