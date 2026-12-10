"""The propagation of uncertain values through simulations.

`propagate` runs the variables of an `UncertaintyModel` through one
simulation or several scenarios: the draws of the variables (correlated,
quasi-random, see `sbmlsim.uncertainty.draws`) are one dimension `draw` of a
`Scan`, which `Simulator.run` simulates, so a model is compiled once and the
points run in the pool. The result does not depend on the number of workers.

**Scenarios with common random numbers.** Several simulations, e.g. a control
and a treatment, are run with the same draws, so a difference or a ratio of an
output between them is paired and its Monte Carlo variance is much smaller
than with independent draws (Glasserman 2003). An input variable is applied
to the scenarios which declare it, at the same quantile of the distribution
of every scenario, a parameter to every scenario.

**The driver.** What to draw and when to stop is decided by the driver of
sbmlsim-core (`sbmlsim_core.uncertainty.Propagation`, the contract
`propagation/1`), which asks for blocks of draws of every scenario and is told
the outputs of their simulations, a value per draw (a failed draw `NaN`,
excluded and counted); the scans, their results and the checkpoints stay
here. Without `n` the driver draws batches of quasi-random points, doubling
their number (powers of two keep the balance of the Sobol points), until the
half widths of the 95 % intervals of the mean, the standard deviation and the
5 % and 95 % quantiles of every output are at most `rel_tol` times the
standard deviation of the output (0.1 by default, which takes about 2000 draws
of a normal output and more of a skewed one, whose tail quantiles are less
precise), after the adaptive Monte Carlo procedure of the GUM (JCGM 101:2008,
7.9), with the errors of `sbmlsim.uncertainty.statistics`, which are
conservative for quasi-random draws; with `hypotheses` it draws until every
hypothesis is decided after the adjustment for their multiplicity, which the
anytime-valid statements of `sbmlsim.uncertainty.testing` allow (more draws
never reverse a decision). At `n_max` (the last batch is cut to it) a warning
says that the tolerance was not reached or which hypotheses are undecided.
The history of the batches is recorded, and the result of the batches is the
one of a single scan of all the draws: the same draws of Sobol or random
points, the labels, the values and the errors of every batch.

**Blocks and checkpoints.** A `Propagation` of a given number of draws runs
in blocks of draws (`block_size`), which run separately, e.g. as units on
several machines, and merge to the result of the whole propagation: every
block takes its rows of the points of the design of all the draws, so a Latin
hypercube stays one hypercube. With a `checkpoint` directory every block, and
every batch of the adaptive number of draws, is written as netCDF
(`<checkpoint>/<scenario>/draws-<start>-<stop>.nc`, the name of the scenario
percent-encoded) and read instead of simulated when it exists, so the blocks
of separate instances merge and an interrupted propagation resumes with the
same result: the driver asks for the blocks a fresh propagation asks for and
is told the outputs of the blocks which are read as of the ones which are
simulated. A block of another propagation (another model, engine, integrator
settings, observables, kept timecourses, grid of times or draws) is refused.
A ragged timecourse is padded to the longest block, as a run pads it to its
longest point. Consecutive blocks of one instance run in spans of a block per
worker of its simulator (`Propagation.run_blocks`), whose result is cut into
the results of the blocks, each the one a block run alone gives.

The `UncertaintyResult` has the results of the scenarios, the variables and
the record (seed, design, number of draws, history, covariances), and gives
the summaries with their Monte Carlo errors, the values of an output over the
draws and the contrasts between scenarios.

Glasserman P (2003). Monte Carlo Methods in Financial Engineering. Springer.
JCGM 101:2008. Evaluation of measurement data, Supplement 1 to the Guide to
the expression of uncertainty in measurement: propagation of distributions
using a Monte Carlo method.
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import numpy as np
import pandas as pd
import xarray as xr

from sbmlsim import parallel
from sbmlsim.atomic import atomic_path
from sbmlsim.engine import core_module
from sbmlsim.events import emit
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.result.netcdf import json_attributes
from sbmlsim.result.scan import (
    BLOCK,
    INDEX,
    MAX_ERRORS,
    POINT,
    STATUS,
    LostErrors,
    ScanResult,
    pad_points,
    part_errors,
    trim_points,
)
from sbmlsim.simulation.definition import Simulation
from sbmlsim.simulation.sampling.distributions import encode_number, with_unit
from sbmlsim.simulation.sampling.references import references
from sbmlsim.simulation.scan import Design, Dimension, Scan
from sbmlsim.simulator.simulator import Simulator, settings_record
from sbmlsim.uncertainty.sources import UncertaintyModel, Variable
from sbmlsim.uncertainty.statistics import (
    first_order_given_data,
    mean_se,
    quantile_ci,
    sd_se,
)
from sbmlsim.uncertainty.testing import (
    Hypothesis,
    TestReport,
    TestResult,
    bound_in_unit,
    probability,
)
from sbmlsim.units import Quantity, host_units, short_unit

logger = logging.getLogger(__name__)

#: the dimension of the draws in the results
DRAW: str = "draw"

#: the name of the scenario of a single simulation
DEFAULT_SCENARIO: str = "default"

#: the quantiles of a summary by default
QUANTILES: tuple[float, ...] = (0.025, 0.05, 0.5, 0.95, 0.975)

#: the attribute of a checkpoint file with the configuration of its block
CHECKPOINT: str = "propagation"


class CheckpointMismatch(ValueError):
    """A checkpoint file is the block of another propagation."""


def _magnitudes(values: Any) -> np.ndarray:
    """Get the magnitudes of draws, the unit is the one of the variable."""
    if isinstance(values, Quantity):
        return np.asarray(values.magnitude, dtype=float)
    return np.asarray(values, dtype=float)


def _per_draw(values: xr.DataArray) -> np.ndarray:
    """Get the values of an output which is one value per draw.

    Raises:
        ValueError: for an output with another dimension, e.g. a timecourse,
            whose draws would be pooled over its time.
    """
    if values.dims != (DRAW,):
        raise ValueError(
            f"The output '{values.name}' is not one value per draw, it has the "
            f"dimensions {values.dims}; reduce the timecourse with an "
            f"observable, e.g. `at`, `max` or a `PK` parameter."
        )
    return np.asarray(values.values, dtype=float)


def _variable_dict(variable: Variable) -> dict[str, Any]:
    """Get a variable as a dictionary of JSON types."""
    return {
        "key": variable.key,
        "targets": list(variable.targets),
        "distribution": variable.distribution.to_dict(),
        "kind": variable.kind,
        "source": variable.source,
        "by_scenario": {s: d.to_dict() for s, d in variable.by_scenario.items()},
    }


@dataclass
class UncertaintyResult:
    """The result of a propagation, see the module.

    Attributes:
        results: scenario -> the result of the scan over the draws.
        variables: the variables of the analysis.
        record: what the propagation did, JSON types: the seed, the design,
            the number of draws, the history, the variables and the
            covariances.
    """

    results: dict[str, ScanResult]
    variables: list[Variable] = field(default_factory=list)
    record: dict[str, Any] = field(default_factory=dict)

    @property
    def scenarios(self) -> tuple[str, ...]:
        """Get the names of the scenarios."""
        return tuple(self.results)

    def _scenario(self, scenario: str | None) -> str:
        """Get the scenario of a call, the only one by default.

        Raises:
            ValueError: without a scenario of several, or for an unknown one.
        """
        if scenario is None:
            if len(self.results) != 1:
                raise ValueError(
                    f"The result has the scenarios {list(self.results)}, name one."
                )
            return next(iter(self.results))
        if scenario not in self.results:
            raise ValueError(
                f"The scenario '{scenario}' is none of {list(self.results)}."
            )
        return scenario

    def values(self, output: str, scenario: str | None = None) -> xr.DataArray:
        """Get the values of an output over the draws.

        Args:
            output: a variable of the result, e.g. `pk.cmax` or `[C]`.
            scenario: the scenario, the only one by default.

        Returns:
            The values with the dimension `draw` (and the time of a
            timecourse), the unit in `attrs["units"]`.

        Raises:
            ValueError: for an output which the result does not have.
        """
        result = self.results[self._scenario(scenario)]
        if output not in result.ds.data_vars:
            raise ValueError(
                f"The output '{output}' is none of {sorted(map(str, result.ds.data_vars))}."
            )
        values = result.ds[output].copy()
        values.attrs["units"] = result.units.get(output, "")
        return values

    def contrast(
        self,
        output: str,
        a: str,
        b: str,
        kind: Literal["ratio", "difference"] = "ratio",
    ) -> xr.DataArray:
        """Get the paired contrast of an output between two scenarios.

        The draws of the scenarios are the same, so the contrast of a draw is
        the effect of the scenarios for these values of the variables.

        Args:
            output: the output.
            a: the scenario of the numerator, or the minuend.
            b: the scenario of the denominator, or the subtrahend.
            kind: `ratio` (`a / b`) or `difference` (`a - b`).

        Returns:
            The contrast over the draws, named `<output>:<a>/<b>` or
            `<output>:<a>-<b>`.

        Raises:
            ValueError: for another kind.
        """
        x, y = self.values(output, a), self.values(output, b)
        if kind == "ratio":
            with np.errstate(divide="ignore", invalid="ignore"):
                # a zero denominator is an infinite ratio, 0 / 0 a failed draw
                contrast = x / y
            contrast.attrs["units"] = ""
            return contrast.rename(f"{output}:{a}/{b}")
        if kind == "difference":
            contrast = x - y
            contrast.attrs["units"] = x.attrs.get("units", "")
            return contrast.rename(f"{output}:{a}-{b}")
        raise ValueError(f"The kind {kind!r} is none of 'ratio' and 'difference'.")

    def probability(
        self,
        output: str | xr.DataArray,
        *,
        scenario: str | None = None,
        **kwargs: Any,
    ) -> TestResult:
        """Get the probability that an output satisfies a hypothesis.

        Args:
            output: an output, or values over the draws, e.g. a `contrast`.
            scenario: the scenario of an output, the only one by default.
            kwargs: the hypothesis and the threshold, see
                `sbmlsim.uncertainty.testing.probability`.

        Returns:
            The statement with its Monte Carlo interval, which names the
            output of a given scenario `<output>:<scenario>`, as a contrast
            names its scenarios.
        """
        values = (
            self._scenario_values(output, scenario)
            if isinstance(output, str)
            else output
        )
        return probability(values, **kwargs)

    def _scenario_values(self, output: str, scenario: str | None) -> xr.DataArray:
        """Get the values of an output, named `<output>:<scenario>` for a scenario."""
        values = self.values(output, scenario)
        return values if scenario is None else values.rename(f"{output}:{scenario}")

    def hypothesis_values(self, hypothesis: Hypothesis) -> xr.DataArray:
        """Get the values of the output of a hypothesis: of its scenario or contrast.

        The values are named `<output>:<scenario>` for a hypothesis with a
        scenario and as the `contrast` for one with a contrast, so its
        statement names them.
        """
        if hypothesis.contrast is not None:
            a, b = hypothesis.contrast
            return self.contrast(hypothesis.output, a, b, hypothesis.kind)
        return self._scenario_values(hypothesis.output, hypothesis.scenario)

    def test(
        self,
        hypotheses: Sequence[Hypothesis],
        adjust: Literal["bonferroni", "none"] = "bonferroni",
    ) -> TestReport:
        """Get the statements of hypotheses, adjusted for their multiplicity.

        Args:
            hypotheses: the hypotheses.
            adjust: the adjustment, see `sbmlsim.uncertainty.testing.TestReport`.

        Returns:
            The report of the statements.
        """
        return TestReport(
            [h.evaluate(self.hypothesis_values(h)) for h in hypotheses], adjust
        )

    def outputs(self) -> list[str]:
        """Get the outputs which are a value per draw, the values per simulation."""
        result = next(iter(self.results.values()))
        return [
            str(name)
            for name, data in result.ds.data_vars.items()
            if data.dims == (DRAW,) and str(name) != "status"
        ]

    def summary(
        self,
        outputs: Sequence[str] | None = None,
        quantiles: Sequence[float] = QUANTILES,
        level: float = 0.95,
    ) -> pd.DataFrame:
        """Get the summaries of outputs with their Monte Carlo errors.

        Args:
            outputs: the outputs, values per draw; every one by default.
            quantiles: the quantiles.
            level: the level of the intervals of the quantiles.

        Returns:
            One row per scenario and output: `scenario`, `output`, `unit`,
            `n` (the draws which did not fail), `n_failed`, `mean`, `mean_se`, `sd`,
            `sd_se` and per quantile `q<q>` with `q<q>_low` and `q<q>_high`,
            the ends of its distribution-free interval, see
            `sbmlsim.uncertainty.statistics`.
        """
        rows: list[dict[str, Any]] = []
        for scenario in self.scenarios:
            for output in outputs if outputs is not None else self.outputs():
                values = _per_draw(self.values(output, scenario))
                mean, mean_error, n = mean_se(values)
                sd, sd_error, _ = sd_se(values)
                row: dict[str, Any] = {
                    "scenario": scenario,
                    "output": output,
                    "unit": self.results[scenario].units.get(output, ""),
                    "n": n,
                    "n_failed": int(values.size - n),
                    "mean": mean,
                    "mean_se": mean_error,
                    "sd": sd,
                    "sd_se": sd_error,
                }
                for q in quantiles:
                    estimate, low, high, _ = quantile_ci(values, q, level)
                    row[f"q{q:g}"] = estimate
                    row[f"q{q:g}_low"] = low
                    row[f"q{q:g}_high"] = high
                rows.append(row)
        return pd.DataFrame(rows)

    def _draws_of(self, variable: Variable, scenario: str) -> np.ndarray | None:
        """Get the draws of a variable from the coordinates of a result."""
        coords = self.results[scenario].ds.coords
        for target in variable.targets:
            for name in (target, f"{DRAW}.{target}"):
                if name in coords:
                    return np.asarray(coords[name].values, dtype=float)
        return None

    def contributions(self, output: str, scenario: str | None = None) -> pd.DataFrame:
        """Get the contribution of every variable to the variance of an output.

        The first-order index of every variable from the draws of the
        propagation, see `statistics.first_order_given_data`; no further
        simulations. A variable of a covariance is flagged `correlated`: its
        index includes the effect of the variables it is correlated with.

        Args:
            output: an output which is a value per draw.
            scenario: the scenario, the only one by default.

        Returns:
            The variables, `variable`, `index` and `correlated`, the largest
            index first.
        """
        name = self._scenario(scenario)
        y = _per_draw(self.values(output, name))
        correlated = {
            target for c in self.record.get("covariance", []) for target in c["targets"]
        }
        rows = []
        for variable in self.variables:
            x = self._draws_of(variable, name)
            if x is None:
                continue
            rows.append(
                {
                    "variable": variable.key,
                    "index": first_order_given_data(x, y),
                    "correlated": variable.key in correlated,
                }
            )
        return (
            pd.DataFrame(rows, columns=pd.Index(["variable", "index", "correlated"]))
            .sort_values("index", ascending=False, kind="stable")
            .reset_index(drop=True)
        )

    def to_netcdf(self, path: str | Path) -> None:
        """Write the result into a directory: a netCDF file per scenario and the record.

        Args:
            path: the directory, created if it does not exist.
        """
        directory = Path(path)
        directory.mkdir(parents=True, exist_ok=True)
        for k, result in enumerate(self.results.values()):
            result.to_netcdf(directory / f"scenario_{k}.nc")
        (directory / "record.json").write_text(
            json.dumps(
                {
                    "scenarios": list(self.results),
                    "record": self.record,
                    "variables": [_variable_dict(v) for v in self.variables],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    @classmethod
    def from_netcdf(cls, path: str | Path) -> UncertaintyResult:
        """Read a result written by `to_netcdf`."""
        from sbmlsim.simulation.sampling.distributions import distribution_from_dict

        directory = Path(path)
        content = json.loads((directory / "record.json").read_text(encoding="utf-8"))
        results = {
            scenario: ScanResult.from_netcdf(directory / f"scenario_{k}.nc")
            for k, scenario in enumerate(content["scenarios"])
        }
        variables = [
            Variable(
                v["key"],
                tuple(v["targets"]),
                distribution_from_dict(v["distribution"]),
                v["kind"],
                v["source"],
                by_scenario={
                    s: distribution_from_dict(d)
                    for s, d in v.get("by_scenario", {}).items()
                },
            )
            for v in content["variables"]
        ]
        return cls(results, variables, content["record"])


def _scenario_values(
    variables: Sequence[Variable],
    draws: Mapping[str, Any],
    simulation: Simulation,
) -> dict[str, Any]:
    """Get the values of the targets of a scenario: its inputs and every parameter."""
    declared = {use.target for use in simulation.uncertain_values()}
    values: dict[str, Any] = {}
    for variable in variables:
        for target in variable.targets:
            if variable.source == "parameter" or target in declared:
                values[target] = draws[variable.key]
    return values


def _hypothesis_dict(
    hypothesis: Hypothesis, units: Mapping[str, str]
) -> dict[str, Any]:
    """Get a hypothesis as the driver reads it, its bounds numbers in the unit of its values.

    The values of a ratio of scenarios have no unit, those of a scenario or a
    difference the unit of the output; a bound of an output of no known unit
    is its magnitude, the driver refuses the output when it is told.

    Raises:
        ValueError: for a bound whose unit does not fit.
    """
    if hypothesis.contrast is not None and hypothesis.kind == "ratio":
        unit: str | None = ""
    else:
        unit = units.get(hypothesis.output)

    def bound(value: Any) -> float | None:
        if value is None:
            return None
        if unit is None:
            return float(_magnitudes(value))
        return bound_in_unit(value, unit)

    return hypothesis.to_dict() | {
        "greater": bound(hypothesis.greater),
        "less": bound(hypothesis.less),
        "between": (
            None
            if hypothesis.between is None
            else [bound(b) for b in hypothesis.between]
        ),
    }


def _merged_attrs(dss: Sequence[xr.Dataset], n: int) -> dict[str, Any]:
    """Get the attributes of the batches of a scenario as the ones of one scan.

    The dimension of the draws has the labels and values of every batch and
    the options of its design the number of all the draws; the errors of the
    failed points are the ones of every batch.
    """
    attrs = copy.deepcopy(dss[0].attrs)
    scan = attrs.get("scan")
    if isinstance(scan, dict):
        (dimension,) = [d for d in scan["dimensions"] if d["id"] == DRAW]
        others = [
            next(d for d in ds.attrs["scan"]["dimensions"] if d["id"] == DRAW)
            for ds in dss[1:]
        ]
        for other in others:
            dimension["labels"] = list(dimension["labels"]) + list(other["labels"])
            for target, value in dimension["values"].items():
                more = other["values"][target]
                if isinstance(value, dict):
                    value["value"] = list(value["value"]) + list(more["value"])
                else:
                    dimension["values"][target] = list(value) + list(more)
        design = dimension.get("design")
        if isinstance(design, dict):
            design["options"] = design.get("options", {}) | {"start": 0, "n": n}
    if "errors" in attrs:
        attrs["errors"] = [e for ds in dss for e in ds.attrs.get("errors", [])][
            :MAX_ERRORS
        ]
    return attrs


def _directories(names: Sequence[str]) -> dict[str, str]:
    """Get the directories of the checkpoints of the scenarios.

    A directory is the name of its scenario percent-encoded, every character
    but letters, digits and `_.-~` (`urllib.parse.quote`), so the encoding
    is reversible and has no separator, and `.` and `..` are `%2E` and
    `%2E%2E`.

    Returns:
        Scenario -> its directory.

    Raises:
        ValueError: for an empty name or two names whose directories differ
            only in case, which a file system may not tell apart.
    """
    directories: dict[str, str] = {}
    folded: dict[str, str] = {}
    for name in names:
        if not name:
            raise ValueError(
                "A scenario with a checkpoint needs a name, its directory."
            )
        directory = quote(name, safe="")
        if directory in (".", ".."):
            directory = directory.replace(".", "%2E")
        other = folded.setdefault(directory.casefold(), name)
        if other != name:
            raise ValueError(
                f"The scenarios '{other}' and '{name}' differ only in case, their "
                f"directories of the checkpoints may be one directory."
            )
        directories[name] = directory
    return directories


def _model_fingerprint(model: SBMLModel) -> str:
    """Get the SHA-256 of what a loaded model simulates.

    Its engine, the SBML it loaded (`SBMLModel.sbml`), its added parameters,
    its changes and its selections. The last entry, an optimization level of
    the compilation which a model has not, is `"None"`, so the fingerprint of
    a checkpoint written by an earlier release keeps its value.
    """
    content = repr(
        (
            str(model.engine),
            model.sbml,
            sorted((str(k), repr(v)) for k, v in (model.parameters or {}).items()),
            sorted((str(k), str(v)) for k, v in (model.changes or {}).items()),
            repr(model.selections),
            "None",
        )
    )
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def _time_record(time: Any) -> Any:
    """Get the grid of times of a run as JSON types, `None` without one."""
    if time is None:
        return None
    if isinstance(time, Quantity):
        return {
            "value": np.asarray(time.magnitude, dtype=float).ravel().tolist(),
            "unit": str(time.units),
        }
    return np.asarray(time, dtype=float).ravel().tolist()


class Propagation:
    """A propagation of uncertain values in blocks of draws, see the module.

    A propagation of a given number of draws `n` runs in blocks of draws,
    `blocks`, which run separately, e.g. on several machines, and merge to the
    result of the whole propagation (`run`): every block takes its rows of the
    `n` points of the design, so a Latin hypercube stays one hypercube, and the
    result of the blocks is the one of a single block of all the draws. The
    adaptive number of draws runs its rounds one after the other, every round
    a block of the continued sequence. The blocks, their draws and the rounds
    are the ones the driver of sbmlsim-core asks for, which is told the
    outputs of every block, see the module.

    With a `checkpoint` directory every block is written as
    `<checkpoint>/<scenario>/draws-<start>-<stop>.nc` once it ran, atomically,
    and a block whose files exist for every scenario is read instead of
    simulated, so the blocks of separate instances merge and a run resumes
    from the blocks it finished. The directory of a scenario is its name
    percent-encoded (`urllib.parse.quote`, `.` and `..` as `%2E` and
    `%2E%2E`). A file has the configuration of its block, which a read
    compares and removes, see `_read`. A checkpointed block is used as it is
    read, so its result does not depend on whether it was simulated or read.

    Attributes:
        scenarios: the simulations by the name of their scenario.
        variables: the uncertain variables.
        seed: the seed, drawn when none was given.
        design: the design of the draws.
        n: the number of draws, `None` for the adaptive number.
        block_size: the draws of a block, `None` for one block of `n`.
        checkpoint: the directory of the checkpoints, `None` for none.
    """

    def __init__(
        self,
        model: Any,
        simulation: Simulation | Mapping[str, Simulation],
        uq: UncertaintyModel,
        observables: Sequence[Any] = (),
        *,
        outputs: Sequence[str] | None = None,
        hypotheses: Sequence[Hypothesis] = (),
        adjust: Literal["bonferroni", "none"] = "bonferroni",
        n: int | None = None,
        rel_tol: float = 0.1,
        n_start: int = 256,
        n_max: int = 16384,
        design: Literal["sobol", "lhs", "random"] | None = None,
        seed: int | None = None,
        simulator: Simulator | None = None,
        keep: Sequence[str] | None = None,
        time: Any = None,
        on_error: Literal["raise", "flag"] = "flag",
        checkpoint: str | Path | None = None,
        block_size: int | None = None,
    ) -> None:
        """Check the propagation and load its model, see `propagate`.

        Args:
            model: the model, loaded or a source.
            simulation: the simulation, or the scenarios by their name.
            uq: what is uncertain.
            observables: the observables of the run, e.g. a `PK`.
            outputs: the outputs of the adaptive stopping and of the summary.
            hypotheses: the hypotheses of the adaptive stopping.
            adjust: the adjustment of the hypotheses, see `TestReport`.
            n: the number of draws; `None` for the adaptive number.
            rel_tol: the tolerance of the adaptive stopping.
            n_start: the draws of the first round of the adaptive stopping.
            n_max: the most draws of the adaptive stopping.
            design: `sobol`, `lhs` (only with `n`) or `random`.
            seed: the seed, `None` draws one, which `seed` keeps.
            simulator: the simulator, `Simulator()` by default.
            keep: the timecourses the results keep, see `Simulator.run`.
            time: a grid of times the timecourses are interpolated onto.
            on_error: `flag` (a failed draw is `NaN` and counted) or `raise`.
            checkpoint: the directory of the checkpoints of the blocks.
            block_size: the draws of a block of `n`; one block by default.

        Raises:
            ValueError: see `propagate`.
        """
        scenarios = (
            {DEFAULT_SCENARIO: simulation}
            if isinstance(simulation, Simulation)
            else dict(simulation)
        )
        self._directories = (
            _directories(list(scenarios)) if checkpoint is not None else {}
        )
        self.scenarios: dict[str, Simulation] = scenarios
        self.variables: list[Variable] = list(uq.variables(scenarios))
        self.n: int | None = n
        self.block_size: int | None = block_size
        self.checkpoint: Path | None = (
            Path(checkpoint) if checkpoint is not None else None
        )
        self.seed: int = (
            seed if seed is not None else int(np.random.default_rng().integers(2**31))
        )
        self._uq = uq
        self._observables = list(observables)
        self._outputs = list(outputs) if outputs is not None else None
        self._hypotheses = list(hypotheses)
        self._keep = keep
        self._time = time
        self._on_error: Literal["raise", "flag"] = on_error
        self._settings: dict[str, Any] = {
            "design": design,
            "seed": self.seed,
            "n": n,
            "block_size": block_size,
            "rel_tol": rel_tol,
            "n_start": n_start,
            "n_max": n_max,
            "outputs": self._outputs,
            "adjust": adjust,
        }
        # the driver checks the propagation before the model is loaded and the
        # references are read, with references and bounds of no unit
        self._open(
            {
                name: {
                    v.key: 1.0 for v in self.variables if v.marginal(name).is_relative
                }
                for name in scenarios
            },
            {},
        )
        self._simulator = simulator if simulator is not None else Simulator()
        self._loaded = self._simulator.load(model)
        # what a checkpoint of a block was run with besides its scan, see
        # `_read`: the observables, the kept timecourses, the grid of times
        # and the errors give the variables of a block
        self._configuration: dict[str, Any] = json_attributes(
            {
                "model": _model_fingerprint(self._loaded),
                "engine": self._simulator.engine,
                "integrator_settings": settings_record(
                    self._simulator.integrator_settings
                ),
                "observables": [o.to_dict() for o in self._observables],
                "keep": list(keep) if keep is not None else None,
                "time": _time_record(time),
                "on_error": on_error,
            }
        )
        # the units of the outputs give the bounds of the hypotheses
        units = (
            self._simulator.output_units(
                self._loaded,
                next(iter(scenarios.values())),
                self._observables or None,
                time=time,
                keep=keep,
            )
            if self._hypotheses
            else {}
        )
        self._driver = self._open(self._references(), units)
        self.design: Literal["sobol", "lhs", "random"] = self._driver.record()["design"]
        # the draws the driver asked for, per scenario and variable, from 0
        self._asked: dict[str, dict[str, tuple[np.ndarray, str | None]]] = {}
        # the blocks of `n`, asked for at once, `None` before they are
        self._blocks: list[range] | None = None
        # the blocks the driver was told, in their order, and whether it is done
        self._told: list[range] = []
        self._done = False
        # the results of the blocks which ran or were read, per scenario
        self._results: dict[tuple[int, int], dict[str, xr.Dataset]] = {}

    def _open(
        self, refs: Mapping[str, Mapping[str, Any]], units: Mapping[str, str]
    ) -> Any:
        """Open the driver of sbmlsim-core of the propagation, see the module.

        Args:
            refs: scenario -> variable -> the reference of a relative
                distribution.
            units: output -> its unit, which the bounds of the hypotheses are
                numbers in.

        Returns:
            The driver, a `sbmlsim_core.uncertainty.Propagation`.

        Raises:
            ValueError: for a propagation the driver refuses, see `propagate`.
        """
        request: dict[str, Any] = {
            "scenarios": list(self.scenarios),
            "variables": [_variable_dict(v) for v in self.variables],
            "covariance": [c.to_dict() for c in self._uq.covariance],
            "references": {name: dict(r) for name, r in refs.items() if r},
            **self._settings,
            "hypotheses": [_hypothesis_dict(h, units) for h in self._hypotheses],
            "units": dict(units),
            "short_units": {output: short_unit(u) for output, u in units.items()},
        }
        definitions = host_units(json.dumps(request, default=repr))
        if definitions:
            request["unit_definitions"] = definitions
        return core_module("uncertainty").Propagation(request)

    def _references(self) -> dict[str, dict[str, Any]]:
        """Get the references of the relative distributions of every scenario.

        The value of the target of a relative distribution after the
        pre-initialization of the scenario, see
        `sbmlsim.simulation.sampling.references`.
        """
        refs: dict[str, dict[str, Any]] = {}
        for name, simulation in self.scenarios.items():
            relative = [v for v in self.variables if v.marginal(name).is_relative]
            if relative:
                found = references(
                    self._loaded, [v.targets[0] for v in relative], simulation
                )
                refs[name] = {
                    v.key: encode_number(found[v.targets[0]]) for v in relative
                }
        return refs

    def _ask(self) -> list[range]:
        """Ask the driver for draws until it waits for the outputs of blocks.

        The draws are kept per scenario and variable; the blocks of `n` are
        the ones the driver waits for first.

        Returns:
            The blocks the driver waits for, none once it is done.

        Raises:
            RuntimeError: if the driver asks for draws which do not continue the
                draws of the scenario asked before, which the kept draws could
                not hold in their order.
        """
        while True:
            ask = self._driver.ask()
            if ask["kind"] == "draws":
                scenario, start, stop = ask["scenario"], ask["start"], ask["stop"]
                drawn = self._asked.setdefault(scenario, {})
                for key, values in ask["values"].items():
                    before = drawn.get(key, (np.empty(0), None))[0]
                    added = np.asarray(values["values"])
                    if start != before.size or stop - start != added.size:
                        raise RuntimeError(
                            f"The draws {start}-{stop} of '{key}' in the scenario "
                            f"'{scenario}' do not continue the {before.size} "
                            "draws asked before."
                        )
                    drawn[key] = (np.concatenate([before, added]), values["unit"])
                continue
            if ask["kind"] == "pending":
                pending = [range(start, stop) for start, stop in ask["blocks"]]
                if self.n is not None and self._blocks is None:
                    # the driver asks for every block of `n` before it is told any
                    self._blocks = pending
                return pending
            if not self._done:
                self._done = True
                for warning in self._driver.warnings:
                    logger.warning("%s", warning)
            return []

    def blocks(self) -> list[range]:
        """Get the blocks of the draws of `n`, which the driver asks for.

        Returns:
            The draws `[k * block_size, min(n, (k + 1) * block_size))`, one
            block of all `n` draws without a block size.

        Raises:
            ValueError: without `n`, whose rounds are not known before they run.
        """
        if self.n is None:
            raise ValueError(
                "The blocks of a propagation need the number of draws `n`: the "
                "rounds of the adaptive number of draws are not known before "
                "they run."
            )
        if self._blocks is None:
            self._ask()
        return list(self._blocks or [])

    def _check_block(self, block: range) -> None:
        """Check that a block is consecutive draws of the propagation.

        Raises:
            ValueError: for a block which is empty, has a step or is not
                within the draws of `n`.
        """
        if block.step != 1 or len(block) == 0 or block.start < 0:
            raise ValueError(
                f"The block {block} is no range of consecutive draws from 0."
            )
        if self.n is not None and block.stop > self.n:
            raise ValueError(
                f"The block {block} is not within the {self.n} draws of the "
                f"propagation."
            )

    def _draws(self, block: range, name: str) -> dict[str, Any]:
        """Get the draws of a block of a scenario, the ones the driver asked for.

        With `n` the rows of the `n` points of the design, which the driver
        draws once, so a Latin hypercube is one hypercube in every block;
        without `n` the points of the rounds continue the sequence.

        Raises:
            ValueError: for draws the driver did not ask for.
        """
        if self.n is not None:
            self.blocks()
        drawn = self._asked.get(name, {})
        asked = min((len(values) for values, _ in drawn.values()), default=0)
        if block.stop > asked:
            raise ValueError(
                f"The draws {block.start}-{block.stop} of the scenario '{name}' "
                f"were not asked for, the propagation asked for {asked} draws."
            )
        return {
            key: with_unit(values[block.start : block.stop], unit)
            for key, (values, unit) in drawn.items()
        }

    def _scan(self, block: range, name: str) -> Scan:
        """Get the scan of the draws of a block of a scenario."""
        scenario = self.scenarios[name]
        values = _scenario_values(self.variables, self._draws(block, name), scenario)
        dimension = Dimension(
            DRAW,
            values=values,
            labels=np.arange(block.start, block.stop),
            design=Design(
                method="propagation",
                distributions={
                    v.key: v.marginal(name).to_dict() for v in self.variables
                },
                options={
                    "seed": self.seed,
                    "design": self.design,
                    "start": block.start,
                    "n": len(block),
                },
            ),
        )
        return Scan(scenario, [dimension])

    def _path(self, block: range, name: str) -> Path:
        """Get the checkpoint file of a block of a scenario."""
        if self.checkpoint is None:
            raise ValueError("The propagation has no checkpoint.")
        directory = self._directories[name]
        return self.checkpoint / directory / f"draws-{block.start}-{block.stop}.nc"

    def _read(self, block: range, name: str) -> xr.Dataset:
        """Read the checkpoint of a block of a scenario.

        The file has the configuration of its block in the attribute
        `CHECKPOINT`, which is removed: the model (`_model_fingerprint`), the
        engine, the integrator settings, the observables, the kept
        timecourses, the grid of times and `on_error`, which give its
        variables, and its scan, i.e. the simulation and the draws.

        Raises:
            CheckpointMismatch: if the file is the block of another
                propagation, naming what differs.
        """
        path = self._path(block, name)
        ds = ScanResult.from_netcdf(path).ds
        found = ds.attrs.pop(CHECKPOINT, None)
        found = found if isinstance(found, dict) else {}
        expected = self._configuration | json_attributes(
            {"scan": self._scan(block, name).to_dict()}
        )
        found = found | {
            "scan": json_attributes({"scan": ds.attrs.get("scan")})["scan"]
        }
        differ = sorted(k for k in expected if expected[k] != found.get(k))
        if differ:
            raise CheckpointMismatch(
                f"The checkpoint '{path}' is a block of another propagation, it "
                f"differs in {', '.join(differ)}: use another checkpoint directory."
            )
        return ds

    def checkpointed(self, block: range) -> bool:
        """Check whether a block has its checkpoint files for every scenario.

        Args:
            block: consecutive draws.

        Returns:
            Whether the propagation has a checkpoint and the files of the block
            exist in it for every scenario; whether they are blocks of this
            propagation is checked when they are read.
        """
        return self.checkpoint is not None and all(
            self._path(block, name).exists() for name in self.scenarios
        )

    def run_block(self, block: range) -> None:
        """Run the draws of a block in every scenario.

        A block which ran or was read before is not run again. With a
        checkpoint a block whose files exist for every scenario is read, else
        it is simulated and written, see the class.

        Args:
            block: consecutive draws, within `n` if given.

        Raises:
            ValueError: for a block which is no consecutive draws of the
                propagation.
            CheckpointMismatch: for a checkpoint of another propagation.
        """
        self._check_block(block)
        key = (block.start, block.stop)
        if key in self._results:
            return
        if self.checkpointed(block):
            logger.info(
                "The draws %s-%s of the propagation are read from '%s'.",
                block.start,
                block.stop,
                self.checkpoint,
            )
            self._results[key] = {
                name: self._read(block, name) for name in self.scenarios
            }
            self._emit_block(block)
            return
        self._store(
            block, {name: self._simulate(block, name) for name in self.scenarios}
        )

    def run_blocks(self, blocks: Sequence[range]) -> None:
        """Run blocks of draws in every scenario, consecutive ones in one run.

        A block which ran or was read before is not run again, and with a
        checkpoint a block whose files exist for every scenario is read, see
        `run_block`. The other blocks which follow each other without a gap
        run in spans of as many blocks as the simulator has workers (one for a
        serial simulator), a span one run of its draws per scenario on the
        workers, so the blocks of a propagation run in parallel whatever their
        size and are kept once their span ran; a block given twice runs once.
        The result of a span is cut into the results of its blocks, each
        bitwise the result of `run_block` of the block alone, which are
        written as their checkpoints. A block whose messages of failed draws
        the span does not keep (`LostErrors`) runs alone.

        Args:
            blocks: consecutive draws each, within `n` if given.

        Raises:
            ValueError: for a block which is no consecutive draws of the
                propagation.
            CheckpointMismatch: for a checkpoint of another propagation.
        """
        for block in blocks:
            self._check_block(block)
        pending: list[range] = []
        for start, stop in sorted({(b.start, b.stop) for b in blocks}):
            block = range(start, stop)
            if (start, stop) in self._results or self.checkpointed(block):
                self.run_block(block)
            else:
                pending.append(block)
        # a span of a block per worker, so its blocks are kept once it ran
        limit = max(
            1,
            parallel.resolve_workers(
                self._simulator.n_workers, sum(len(b) for b in pending)
            ),
        )
        spans: list[list[range]] = []
        for block in pending:
            if spans and spans[-1][-1].stop == block.start and len(spans[-1]) < limit:
                spans[-1].append(block)
            else:
                spans.append([block])
        for span in spans:
            if len(span) == 1:
                self.run_block(span[0])
                continue
            draws = range(span[0].start, span[-1].stop)
            parts: dict[range, dict[str, ScanResult]] = {b: {} for b in span}
            for name in self.scenarios:
                result = self._simulate(draws, name)
                for block in span:
                    try:
                        parts[block][name] = self._part(result, draws, block, name)
                    except LostErrors as err:
                        logger.info("%s", err)
                        parts[block][name] = self._simulate(block, name)
            for block in span:
                self._store(block, parts[block])

    def _simulate(self, block: range, name: str) -> ScanResult:
        """Simulate the draws of a block of a scenario.

        A scenario of a seed (a model with draws of distrib, see
        `sbmlsim.simulation.scan`) draws the draws of distrib of the draw `j`
        from `child_seed(seed, j)`, whatever block the draw is in: the block
        runs as the points `block` of the scan of the draws from 0, which
        sbmlsim-core gives the child seeds of their flat indices, and its
        result is turned into the one of the scan of the block. So the draws
        of a propagation do not depend on its blocks, its rounds or its
        workers.
        """
        scan = self._scan(block, name)
        if scan.seed is None:
            return self._simulator.run(
                self._loaded,
                scan,
                self._observables or None,
                time=self._time,
                keep=self._keep,
                on_error=self._on_error,
            )
        result = self._simulator.run(
            self._loaded,
            self._scan(range(block.stop), name),
            self._observables or None,
            time=self._time,
            keep=self._keep,
            on_error=self._on_error,
            points=block,
        )
        ds = result.ds.swap_dims({INDEX: DRAW}).drop_vars(INDEX)
        ds.attrs.pop(BLOCK)
        ds.attrs["scan"] = scan.to_dict()
        return ScanResult(ds)

    def _part(
        self, result: ScanResult, draws: range, block: range, name: str
    ) -> ScanResult:
        """Get the result of a block from the result of a span of draws.

        The draws of the block, `_point` trimmed to its longest draw, the
        record of its scan and the messages of its failed draws, as a run of
        the block gives them, see `ScanResult.part`.

        Raises:
            LostErrors: if the result does not keep the messages of the failed
                draws of the block.
        """
        within = slice(block.start - draws.start, block.stop - draws.start)
        ds = trim_points(result.ds.isel({DRAW: within}))
        attrs = copy.deepcopy(dict(result.ds.attrs))
        attrs["scan"] = self._scan(block, name).to_dict()
        if "errors" in attrs:
            attrs["errors"] = part_errors(
                attrs["errors"],
                result.ds[STATUS].values,
                within,
                f"{block.start}-{block.stop}",
            )
        ds.attrs = attrs
        return ScanResult(ds)

    def _store(self, block: range, results: Mapping[str, ScanResult]) -> None:
        """Keep the results of a block of every scenario, written as checkpoints.

        With a checkpoint the results are the files as they are read, so they
        do not depend on whether a block was simulated or read.
        """
        stored: dict[str, xr.Dataset] = {}
        for name, result in results.items():
            if self.checkpoint is None:
                stored[name] = result.ds
                continue
            path = self._path(block, name)
            path.parent.mkdir(parents=True, exist_ok=True)
            with atomic_path(path) as temporary:
                ScanResult(
                    result.ds.assign_attrs({CHECKPOINT: self._configuration})
                ).to_netcdf(temporary)
            stored[name] = self._read(block, name)
        self._results[(block.start, block.stop)] = stored
        self._emit_block(block)

    def _emit_block(self, block: range) -> None:
        """Report a block as computed or read, per scenario."""
        for name in self.scenarios:
            emit(
                "propagation.block",
                scenario=name,
                start=block.start,
                stop=block.stop,
            )

    def _combined(self, blocks: Sequence[range]) -> dict[str, ScanResult]:
        """Get the results of the scenarios of consecutive blocks from 0.

        The results of the blocks are the one of a single block of all the
        draws, see `_merged_attrs`; a ragged timecourse is padded to the
        longest block, as a run pads it to its longest draw.
        """
        total = blocks[-1].stop
        results = {}
        for name in self.scenarios:
            dss = [self._results[(b.start, b.stop)][name] for b in blocks]
            rows = max(ds.sizes.get(POINT, 0) for ds in dss)
            dss = [pad_points(ds, rows) for ds in dss]
            if len(dss) == 1:
                results[name] = ScanResult(dss[0])
                continue
            ds = xr.concat(dss, dim=DRAW, combine_attrs="override", join="outer")
            ds.attrs = _merged_attrs(dss, total)
            results[name] = ScanResult(ds)
        return results

    def _check_outputs(self, block: range) -> None:
        """Check the outputs on the results of a block.

        Raises:
            ValueError: for an output which is no variable or no value per draw.
        """
        if self._outputs is None:
            return
        # checked here and not only by the driver, which is told the values per
        # draw alone: the message names every variable of the result, and an
        # output which is a variable but no value per draw is refused as such
        dss = self._results[(block.start, block.stop)]
        known = {str(name) for ds in dss.values() for name in ds.data_vars}
        unknown = [name for name in self._outputs if name not in known]
        if unknown:
            raise ValueError(
                f"The outputs {unknown} are no variables of the result: {sorted(known)}."
            )
        first = next(iter(dss.values()))
        for name in self._outputs:
            _per_draw(first[name])

    def _tell(self, block: range) -> None:
        """Tell the driver the outputs of a block in every scenario, a value per draw.

        The outputs are the variables of the results which are a value per
        draw, a failed draw `NaN`; the outputs of the propagation are checked
        on the first block.

        Raises:
            ValueError: see `_check_outputs`, and the errors of the driver,
                e.g. for an output of the adaptive number of draws without a
                draw which did not fail or with infinite draws.
        """
        if not self._told:
            self._check_outputs(block)
        outputs = {
            name: {
                str(output): np.asarray(values.values, dtype=float)
                for output, values in ds.data_vars.items()
                if values.dims == (DRAW,) and str(output) != STATUS
            }
            for name, ds in self._results[(block.start, block.stop)].items()
        }
        self._driver.tell(block.start, block.stop, outputs)
        self._told.append(block)

    def run(self) -> UncertaintyResult:
        """Run the propagation: the blocks of `n` or the rounds the driver asks for.

        The driver asks for blocks of draws until it is done, every block runs
        (or is read from its checkpoint) and the driver is told its outputs,
        see the module. A propagation which ran is not run again.

        Returns:
            The result, see `propagate`.

        Raises:
            ValueError: see `propagate`.
        """
        while not self._done:
            pending = self._ask()
            if not pending:
                break
            self.run_blocks(pending)
            for block in pending:
                self._tell(block)
        blocks = sorted(self._told, key=lambda block: block.start)
        record = self._driver.record() | {
            "hypotheses": [h.to_dict() for h in self._hypotheses]
        }
        return UncertaintyResult(self._combined(blocks), list(self.variables), record)


def propagate(
    model: Any,
    simulation: Simulation | Mapping[str, Simulation],
    uq: UncertaintyModel,
    observables: Sequence[Any] = (),
    *,
    outputs: Sequence[str] | None = None,
    hypotheses: Sequence[Hypothesis] = (),
    adjust: Literal["bonferroni", "none"] = "bonferroni",
    n: int | None = None,
    rel_tol: float = 0.1,
    n_start: int = 256,
    n_max: int = 16384,
    design: Literal["sobol", "lhs", "random"] | None = None,
    seed: int | None = None,
    simulator: Simulator | None = None,
    keep: Sequence[str] | None = None,
    time: Any = None,
    on_error: Literal["raise", "flag"] = "flag",
    checkpoint: str | Path | None = None,
    block_size: int | None = None,
) -> UncertaintyResult:
    """Propagate the uncertain values through a simulation or scenarios, see the module.

    Args:
        model: the model, loaded or a source.
        simulation: the simulation, or the scenarios by their name.
        uq: what is uncertain.
        observables: the observables of the run, e.g. a `PK`.
        outputs: the outputs of the adaptive stopping and of the summary,
            values per simulation; every value per simulation by default,
            none with hypotheses.
        hypotheses: the hypotheses of the adaptive stopping, which draws until
            every one is decided after the adjustment for their multiplicity.
        adjust: the adjustment of the hypotheses, see `TestReport`.
        n: the number of draws; `None` for the adaptive number.
        rel_tol: the tolerance of the adaptive stopping, the half width of the
            intervals of the statistics relative to the standard deviation of
            an output.
        n_start: the draws of the first batch of the adaptive stopping.
        n_max: the most draws of the adaptive stopping.
        design: `sobol`, `lhs` (only with `n`, a Latin hypercube has no
            continuation) or `random`; by default `random` with hypotheses,
            whose statements assume independent draws, else `sobol`.
        seed: the seed, `None` draws one, which the record keeps.
        simulator: the simulator, `Simulator()` by default.
        keep: the timecourses the results keep, see `Simulator.run`.
        time: a grid of times the timecourses are interpolated onto.
        on_error: `flag` (a failed draw is `NaN` and counted) or `raise`.
        checkpoint: the directory the blocks are written into and read from,
            see `Propagation`; `None` keeps them in memory only.
        block_size: the draws of a block of `n`, see `Propagation`; one block
            of all the draws by default.

    Returns:
        The result.

    Raises:
        ValueError: without uncertain values, see `UncertaintyModel.variables`,
            for outputs which are no values per draw, without outputs or
            hypotheses for the adaptive stopping, for an output of the
            adaptive stopping without a draw which did not fail, for a Latin
            hypercube of an adaptive number of draws, for a number of draws or
            a block size, `n_start` or `n_max` which is not positive, for a
            block size without `n`, with a checkpoint for an empty scenario
            name or two which differ only in case, or for a checkpoint of
            another propagation.
    """
    return Propagation(
        model,
        simulation,
        uq,
        observables,
        outputs=outputs,
        hypotheses=hypotheses,
        adjust=adjust,
        n=n,
        rel_tol=rel_tol,
        n_start=n_start,
        n_max=n_max,
        design=design,
        seed=seed,
        simulator=simulator,
        keep=keep,
        time=time,
        on_error=on_error,
        checkpoint=checkpoint,
        block_size=block_size,
    ).run()
