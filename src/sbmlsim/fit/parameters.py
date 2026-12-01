"""Parameter sets, the artifact which connects a fit to its report.

A parameter fit stores its results as `ParameterSets`: named sets of parameter
values with their units. A report is created from the definition of the
optimization problem, the settings of the fit and one or more of these sets, so
that reporting is separate from optimizing and several sets can be compared in
a single report.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sbmlsim.fit.objects import FitParameter
from sbmlsim.units import DimensionalityError, UndefinedUnitError, ureg

logger = logging.getLogger(__name__)


def dump_json(info: dict[str, Any], path: Path | None = None) -> str | Path:
    """Write a dictionary as JSON into a file or a string.

    The JSON of `ParameterSets.to_json` and `IdentifiabilityResult.to_json`.

    Args:
        info: the dictionary.
        path: file to write, the JSON string is returned if it is `None`.

    Returns:
        The path or the JSON string.
    """
    if path is None:
        return json.dumps(info, indent=2)
    with open(path, "w", encoding="utf-8") as f_json:
        json.dump(info, f_json, indent=2)
    return path


def load_json(json_info: str | Path) -> Any:
    """Read JSON from a file or a string, see `dump_json`.

    Args:
        json_info: path of the file or the JSON string.

    Returns:
        The content.
    """
    if isinstance(json_info, Path):
        with open(json_info, encoding="utf-8") as f_json:
            return json.load(f_json)
    return json.loads(json_info)


#: the fields every stored parameter set has, `ParameterSet.to_dict` (and
#: `unapplied`, only when it is not empty)
PARAMETER_SET_KEYS: tuple[str, ...] = ("sid", "values", "units", "cost", "provenance")


@dataclass
class ParameterSet:
    """A named set of parameter values.

    Attributes:
        sid: identifier of the set, used as its label in a report.
        values: value of every parameter by parameter id.
        units: unit of every parameter by parameter id, a unit of pint, the
            model unit if `None`. A set of a problem has the unit of a
            parameter with the unit ids of the model resolved, see
            `OptimizationProblem.parameter_units`.
        cost: cost of the set, if it comes from an optimization.
        provenance: where the set comes from, e.g. the id of an optimization.
        unapplied: the parameters of the set whose value the problem it was
            bound to does not apply, sorted; empty for a set which was never
            bound and for one whose every value took effect. The model keeps
            its own value for such a parameter, so the number the set carries
            is no part of what was simulated, see
            `OptimizationProblem.bind_parameter_set` (#643).
    """

    sid: str
    values: dict[str, float]
    units: dict[str, str | None] = field(default_factory=dict)
    cost: float | None = None
    provenance: str | None = None
    unapplied: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        """Normalize the values, complete the units and sort the unapplied ids.

        Raises:
            ValueError: if a parameter of `unapplied` is not in the values.
        """
        self.values = {pid: float(value) for pid, value in self.values.items()}
        self.units = {pid: self.units.get(pid) for pid in self.values}
        self.unapplied = tuple(sorted(self.unapplied))
        unknown = [pid for pid in self.unapplied if pid not in self.values]
        if unknown:
            raise ValueError(
                f"ParameterSet '{self.sid}': the unapplied parameters "
                f"'{unknown}' are not among its values."
            )

    @property
    def applied(self) -> dict[str, float]:
        """Get the values which took effect, i.e. the values without `unapplied`."""
        return {
            pid: value
            for pid, value in self.values.items()
            if pid not in set(self.unapplied)
        }

    def __len__(self) -> int:
        """Get the number of parameters."""
        return len(self.values)

    def __str__(self) -> str:
        """Get string representation, an unapplied value marked with a star."""
        unapplied = set(self.unapplied)
        values = ", ".join(
            f"{pid}={value:.5g}{'*' if pid in unapplied else ''}"
            for pid, value in self.values.items()
        )
        return f"{self.__class__.__name__}<{self.sid}: {values}>"

    def x(
        self, pids: Sequence[str], units: Mapping[str, str | None] | None = None
    ) -> np.ndarray:
        """Get the values as a vector in the order of the given parameter ids.

        Args:
            pids: parameter ids of the optimization problem.
            units: units to bind the values to. Missing source units assume
                these units; explicit units are converted or rejected.

        Returns:
            Vector of the values.

        Raises:
            KeyError: if the set does not contain one of the parameters.
        """
        missing = [pid for pid in pids if pid not in self.values]
        if missing:
            raise KeyError(
                f"ParameterSet '{self.sid}' does not contain the parameters "
                f"'{missing}', it has '{sorted(self.values)}'."
            )
        values = np.array([self.values[pid] for pid in pids], dtype=float)
        if units is not None:
            for k, pid in enumerate(pids):
                source = self.units.get(pid)
                target = units.get(pid)
                if source is None or source == target:
                    continue
                if target is None:
                    raise ValueError(
                        f"ParameterSet '{self.sid}': '{pid}' has unit '{source}', "
                        "but its target unit is unresolved. Specify FitParameter.unit."
                    )
                try:
                    values[k] = ureg.Quantity(values[k], source).to(target).magnitude
                except (DimensionalityError, UndefinedUnitError) as err:
                    raise ValueError(
                        f"ParameterSet '{self.sid}': cannot convert '{pid}' "
                        f"from '{source}' to '{target}'."
                    ) from err
        return values

    def to_units(self, units: Mapping[str, str | None]) -> ParameterSet:
        """Return a converted copy, retaining labels and provenance."""
        pids = [pid for pid in self.values if pid in units]
        values = dict(self.values)
        values.update(zip(pids, self.x(pids, units), strict=True))
        return ParameterSet(
            self.sid,
            values,
            {**self.units, **{pid: units[pid] for pid in pids}},
            self.cost,
            self.provenance,
            self.unapplied,
        )

    @staticmethod
    def from_fit_parameters(
        parameters: Iterable[FitParameter],
        x: Sequence[float] | np.ndarray,
        sid: str,
        cost: float | None = None,
        provenance: str | None = None,
        units: Mapping[str, str | None] | None = None,
    ) -> ParameterSet:
        """Create a parameter set from the parameters of a problem and a vector.

        Args:
            parameters: fit parameters, they provide the ids and the units.
            x: values in the order of the parameters.
            sid: identifier of the set.
            cost: cost of the set.
            provenance: where the set comes from.
            units: the unit of a parameter by parameter id, which replaces the
                unit of the parameter, e.g. the resolved units of
                `OptimizationProblem.parameter_units`.

        Returns:
            The parameter set.

        Raises:
            ValueError: if the number of values does not match the parameters.
        """
        parameters = list(parameters)
        if len(parameters) != len(x):
            raise ValueError(
                f"'{sid}': '{len(x)}' values for '{len(parameters)}' parameters."
            )
        return ParameterSet(
            sid=sid,
            values={
                p.pid: float(value) for p, value in zip(parameters, x, strict=True)
            },
            units={p.pid: (units or {}).get(p.pid, p.unit) for p in parameters},
            cost=cost,
            provenance=provenance,
        )

    @staticmethod
    def from_model(
        parameters: Iterable[FitParameter],
        x: np.ndarray,
        sid: str = "model",
        units: Mapping[str, str | None] | None = None,
    ) -> ParameterSet:
        """Create the parameter set of the initial values of the model.

        Args:
            parameters: fit parameters, they provide the ids and the units.
            x: values in the order of the parameters.
            sid: identifier of the set.
            units: the unit of a parameter by parameter id, see
                `from_fit_parameters`.

        Returns:
            The parameter set.
        """
        return ParameterSet.from_fit_parameters(
            parameters=parameters,
            x=x,
            sid=sid,
            provenance="initial values of the model",
            units=units,
        )

    def to_dict(self) -> dict[str, Any]:
        """Convert to a dictionary of JSON serializable values."""
        info: dict[str, Any] = {
            "sid": self.sid,
            "values": self.values,
            "units": self.units,
            "cost": self.cost,
            "provenance": self.provenance,
        }
        if self.unapplied:
            # only a set which carries one, so the file of a fit whose values
            # all took effect is the one of sbmlsim 0.39 byte for byte
            info["unapplied"] = list(self.unapplied)
        return info

    @staticmethod
    def from_dict(d: dict[str, Any]) -> ParameterSet:
        """Create a parameter set from a dictionary, the inverse of `to_dict`.

        Raises:
            ValueError: for a dictionary which lacks a field `to_dict` writes,
                e.g. a parameter set of an older version, which
                `sbmlsim.fit.records.migrate` rewrites.
        """
        missing = [k for k in PARAMETER_SET_KEYS if k not in d]
        if missing:
            raise ValueError(
                f"The parameter set lacks {missing}: a parameter set of an older "
                f"version, rewrite it with sbmlsim.fit.records.migrate."
            )
        return ParameterSet(
            sid=d["sid"],
            values=d["values"],
            units=d["units"],
            cost=d["cost"],
            provenance=d["provenance"],
            unapplied=tuple(d.get("unapplied", ())),
        )


@dataclass
class ParameterSets:
    """One or more named parameter sets.

    This is what a fit writes and a report reads; the sets of a report are
    compared with each other, e.g., the fitted parameters against the initial
    values of the model.
    """

    sets: list[ParameterSet] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Check that the identifiers of the sets are unique.

        Raises:
            ValueError: for duplicate identifiers.
        """
        sids = [pset.sid for pset in self.sets]
        if len(sids) > len(set(sids)):
            raise ValueError(f"Parameter sets need unique ids, but got '{sids}'.")

    def __len__(self) -> int:
        """Get the number of sets."""
        return len(self.sets)

    def __iter__(self) -> Iterator[ParameterSet]:
        """Iterate over the sets."""
        return iter(self.sets)

    def __getitem__(self, key: int | str) -> ParameterSet:
        """Get a set by index or by identifier.

        Raises:
            KeyError: if no set has the given identifier.
        """
        if isinstance(key, int):
            return self.sets[key]
        for pset in self.sets:
            if pset.sid == key:
                return pset
        raise KeyError(f"No parameter set '{key}' in '{[p.sid for p in self.sets]}'.")

    def __str__(self) -> str:
        """Get string representation."""
        return f"{self.__class__.__name__}<{[pset.sid for pset in self.sets]}>"

    @staticmethod
    def of(
        parameter_sets: ParameterSets | Iterable[ParameterSet] | ParameterSet,
    ) -> ParameterSets:
        """Accept a single set, an iterable of sets or `ParameterSets`.

        Args:
            parameter_sets: the sets in any of the supported forms.

        Returns:
            The sets as `ParameterSets`.

        Raises:
            ValueError: if no set is given.
        """
        if isinstance(parameter_sets, ParameterSets):
            psets = parameter_sets
        elif isinstance(parameter_sets, ParameterSet):
            psets = ParameterSets([parameter_sets])
        else:
            psets = ParameterSets(list(parameter_sets))

        if not psets.sets:
            raise ValueError("At least one ParameterSet is required.")
        return psets

    def to_df(
        self,
        units: Mapping[str, str | None] | None = None,
        *,
        resolved_units: Mapping[str, str | None] | None = None,
    ) -> pd.DataFrame:
        """Get a DataFrame with one row per parameter and one column per set.

        Args:
            units: the unit to show for a parameter by parameter id, e.g. the
                unit as the user defined it, which a report shows. A parameter
                which is not in it has the unit of the sets, `a|b` when the
                sets disagree.
            resolved_units: units to convert to when display labels are model
                unit ids, which the global unit registry does not know.

        Returns:
            The table with the columns `parameter`, `unit` and one per set.
        """
        pids: list[str] = []
        for pset in self.sets:
            pids.extend(pid for pid in pset.values if pid not in pids)

        data: list[dict[str, Any]] = []
        for pid in pids:
            row: dict[str, Any] = {"parameter": pid}
            if units is not None and pid in units:
                row["unit"] = units[pid]
            else:
                set_units = {
                    pset.units.get(pid) for pset in self.sets if pid in pset.values
                }
                row["unit"] = (
                    next(iter(set_units))
                    if len(set_units) == 1
                    else "|".join(str(unit) for unit in sorted(set_units, key=str))
                )
            for pset in self.sets:
                target = (resolved_units or {}).get(pid, row["unit"])
                if pid not in pset.values:
                    row[pset.sid] = np.nan
                    continue
                convert = target not in (None, "model") and "|" not in target
                if convert:
                    try:
                        ureg.Unit(target)
                    except UndefinedUnitError:
                        known = {s.units.get(pid) for s in self.sets if pid in s.values}
                        if known - {None, target}:
                            raise ValueError(
                                f"Display unit '{target}' requires resolved_units "
                                f"to convert units of '{pid}'."
                            ) from None
                        convert = False
                row[pset.sid] = (
                    pset.x([pid], {pid: target})[0] if convert else pset.values[pid]
                )
            data.append(row)

        return pd.DataFrame(data)

    def to_json(self, path: Path | None = None) -> str | Path:
        """Store the sets as JSON.

        Args:
            path: file to write, the JSON string is returned if it is `None`.

        Returns:
            The path or the JSON string.
        """
        return dump_json({"sets": [pset.to_dict() for pset in self.sets]}, path)

    @staticmethod
    def from_json(json_info: str | Path) -> ParameterSets:
        """Load the sets from a JSON file or string.

        Args:
            json_info: path of the file or the JSON string.

        Returns:
            The parameter sets.
        """
        d = load_json(json_info)
        return ParameterSets([ParameterSet.from_dict(s) for s in d["sets"]])
