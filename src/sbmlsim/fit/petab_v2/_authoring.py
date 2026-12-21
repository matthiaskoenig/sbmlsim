"""Editable PEtab v2 problems backed by the native SBML and PEtab readers."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

from pydantic import AnyUrl
from sbmlsim_core import petab
from sbmlutils.native import inspect_sbml
from sympy import Basic, Float, true
from sympy.printing.str import StrPrinter

from sbmlsim._inspection import entity_index
from sbmlsim.model.model_sbml import read_sbml_file
from sbmlsim.simulator.formula import parse_math


def sympify_petab(formula: Any) -> Any:
    """Parse a PEtab expression without evaluating Python code."""
    return parse_math(str(formula))


class _PetabPrinter(StrPrinter):
    """Spell symbolic edits using PEtab functions, operators and double precision."""

    def _print_Float(self, expr: Float) -> str:
        return repr(float(expr))

    def _print_Piecewise(self, expr: Any) -> str:
        args = []
        for value, condition in expr.args:
            args.append(self._print(value))
            if condition is not true:
                args.append(self._print(condition))
        return f"piecewise({', '.join(args)})"

    def _print_Relational(self, expr: Any) -> str:
        return f"({self._print(expr.lhs)} {expr.rel_op} {self._print(expr.rhs)})"

    def _print_And(self, expr: Any) -> str:
        return "(" + " && ".join(map(self._print, expr.args)) + ")"

    def _print_Or(self, expr: Any) -> str:
        return "(" + " || ".join(map(self._print, expr.args)) + ")"

    def _print_Not(self, expr: Any) -> str:
        return f"!({self._print(expr.args[0])})"

    def _print_Function(self, expr: Any) -> str:
        name = expr.func.__name__.lower()
        if name.startswith(("asin", "acos", "atan", "acot", "asec", "acsc")):
            name = "arc" + name[1:]
        return f"{name}({', '.join(map(self._print, expr.args))})"

    _print_Abs = _print_Function
    _print_Min = _print_Function
    _print_Max = _print_Function


def petab_math_str(expression: Any) -> str:
    """Express a symbolic substitution in PEtab syntax."""
    if isinstance(expression, Basic):
        return _PetabPrinter().doprint(expression).replace("**", "^")
    return str(expression)


@dataclass
class Model:
    model_id: str
    xml: str
    rel_path: Path

    @cached_property
    def sbml_model(self) -> dict[str, Any]:
        return inspect_sbml(self.xml)

    @cached_property
    def _entities(self) -> dict[str, dict[str, Any]]:
        return entity_index(self.sbml_model)

    def has_entity_with_id(self, symbol: str) -> bool:
        return symbol in self._entities

    def get_valid_parameters_for_parameter_table(self) -> set[str]:
        model = self.sbml_model
        ids = {
            x["id"]
            for group in ("parameters", "species", "compartments")
            for x in model[group]
        }
        return ids.difference(rule.get("variable") for rule in model["rules"])


@dataclass
class Change:
    target_id: str
    target_value: Any


@dataclass
class Condition:
    id: str
    changes: list[Change] = field(default_factory=list)


@dataclass
class ExperimentPeriod:
    time: float
    condition_ids: list[str] = field(default_factory=list)


@dataclass
class Experiment:
    id: str
    periods: list[ExperimentPeriod] = field(default_factory=list)


@dataclass
class Observable:
    id: str
    formula: Any
    noise_formula: Any
    noise_distribution: str = "normal"
    name: str | None = None
    observable_placeholders: list[str] = field(default_factory=list)
    noise_placeholders: list[str] = field(default_factory=list)


@dataclass
class Measurement:
    observable_id: str
    measurement: float
    time: float
    experiment_id: str | None = None
    model_id: str | None = None
    observable_parameters: list[Any] = field(default_factory=list)
    noise_parameters: list[Any] = field(default_factory=list)


@dataclass
class Parameter:
    id: str
    lb: float | None
    ub: float | None
    nominal_value: float | str | None
    estimate: bool
    prior_distribution: str | None = None
    prior_parameters: list[float] = field(default_factory=list)
    parameter_scale: str | None = None


@dataclass
class Mapping:
    petab_id: str
    model_id: str | None = None
    name: str | None = None


@dataclass
class ProblemConfig:
    format_version: str = "2.0.0"
    filepath: Path | None = None
    base_path: Path | AnyUrl | None = None
    id: str | None = None
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass
class Table[T]:
    elements: list[T] = field(default_factory=list)
    rel_path: Path | None = None


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, list):
        return ";".join(map(_cell, value))
    if isinstance(value, bool):
        return str(value).lower()
    return petab_math_str(value)


def _rows(item: Any) -> list[dict[str, str]]:
    def row(**values: Any) -> dict[str, str]:
        return {key: _cell(value) for key, value in values.items()}

    if isinstance(item, Condition):
        return [
            row(conditionId=item.id, targetId=c.target_id, targetValue=c.target_value)
            for c in item.changes
        ]
    if isinstance(item, Experiment):
        return [
            row(experimentId=item.id, time=p.time, conditionId=cid)
            for p in item.periods
            for cid in p.condition_ids or [""]
        ]
    if isinstance(item, Observable):
        return [
            row(
                observableId=item.id,
                observableName=item.name,
                observableFormula=item.formula,
                noiseFormula=item.noise_formula,
                noiseDistribution=item.noise_distribution,
                observablePlaceholders=item.observable_placeholders,
                noisePlaceholders=item.noise_placeholders,
            )
        ]
    if isinstance(item, Measurement):
        return [
            row(
                modelId=item.model_id,
                experimentId=item.experiment_id,
                observableId=item.observable_id,
                measurement=item.measurement,
                time=item.time,
                observableParameters=item.observable_parameters,
                noiseParameters=item.noise_parameters,
            )
        ]
    if isinstance(item, Parameter):
        return [
            row(
                parameterId=item.id,
                lowerBound=item.lb,
                upperBound=item.ub,
                nominalValue=item.nominal_value,
                estimate=item.estimate,
                priorDistribution=item.prior_distribution,
                priorParameters=item.prior_parameters,
            )
        ]
    if isinstance(item, Mapping):
        return [
            row(
                petabEntityId=item.petab_id, modelEntityId=item.model_id, name=item.name
            )
        ]
    raise TypeError(f"Unknown PEtab entry {type(item)}")


def _parts(value: str) -> list[str]:
    return [s.strip() for s in value.split(";")] if value else []


def _number(value: str) -> float | None:
    return float(value) if value else None


def _elements(kind: str, rows: list[dict[str, str]]) -> list[Any]:
    if kind == "condition":
        conditions: dict[str, Condition] = {}
        for r in rows:
            sid = r["conditionId"]
            condition = conditions.setdefault(sid, Condition(sid))
            condition.changes.append(
                Change(r["targetId"], sympify_petab(r["targetValue"]))
            )
        return list(conditions.values())
    if kind == "experiment":
        periods: dict[str, dict[float, ExperimentPeriod]] = {}
        for r in rows:
            time = float(r["time"])
            by_time = periods.setdefault(r["experimentId"], {})
            period = by_time.setdefault(time, ExperimentPeriod(time))
            period.condition_ids.extend(_parts(r.get("conditionId", "")))
        return [
            Experiment(sid, [values[t] for t in sorted(values)])
            for sid, values in periods.items()
        ]
    entries: list[Any] = []
    for r in rows:
        if kind == "observable":
            entries.append(
                Observable(
                    r["observableId"],
                    sympify_petab(r["observableFormula"]),
                    sympify_petab(r["noiseFormula"]),
                    r.get("noiseDistribution") or "normal",
                    r.get("observableName") or None,
                    _parts(r.get("observablePlaceholders", "")),
                    _parts(r.get("noisePlaceholders", "")),
                )
            )
        elif kind == "measurement":
            entries.append(
                Measurement(
                    r["observableId"],
                    float(r["measurement"]),
                    float(r["time"]),
                    r.get("experimentId") or None,
                    r.get("modelId") or None,
                    list(map(sympify_petab, _parts(r.get("observableParameters", "")))),
                    list(map(sympify_petab, _parts(r.get("noiseParameters", "")))),
                )
            )
        elif kind == "parameter":
            nominal = r.get("nominalValue", "")
            estimate = r["estimate"].lower()
            if estimate not in {"0", "1", "false", "true", "0.0", "1.0"}:
                raise ValueError(f"Invalid PEtab estimate '{estimate}'")
            entries.append(
                Parameter(
                    r["parameterId"],
                    _number(r.get("lowerBound", "")),
                    _number(r.get("upperBound", "")),
                    nominal if nominal.startswith("array") else _number(nominal),
                    estimate in {"1", "true", "1.0"},
                    r.get("priorDistribution") or None,
                    list(map(float, _parts(r.get("priorParameters", "")))),
                    r.get("parameterScale") or None,
                )
            )
        elif kind == "mapping":
            entries.append(
                Mapping(
                    r["petabEntityId"],
                    r.get("modelEntityId") or None,
                    r.get("name") or None,
                )
            )
    return entries


def load_yaml(path: Path) -> dict[str, Any]:
    return petab.read_manifest(path.read_text(encoding="utf-8-sig"))


def _flatten[T](tables: list[Table[T]]) -> list[T]:
    return [entry for table in tables for entry in table.elements]


_KINDS = (
    "condition",
    "experiment",
    "observable",
    "measurement",
    "parameter",
    "mapping",
)


@dataclass
class Problem:
    """PEtab exchange data. Numerical evaluation stays in sbmlsim-core."""

    config: ProblemConfig = field(default_factory=ProblemConfig)
    models: list[Model] = field(default_factory=list)
    condition_tables: list[Table[Condition]] = field(default_factory=list)
    experiment_tables: list[Table[Experiment]] = field(default_factory=list)
    observable_tables: list[Table[Observable]] = field(default_factory=list)
    measurement_tables: list[Table[Measurement]] = field(default_factory=list)
    parameter_tables: list[Table[Parameter]] = field(default_factory=list)
    mapping_tables: list[Table[Mapping]] = field(default_factory=list)

    @property
    def conditions(self) -> list[Condition]:
        return _flatten(self.condition_tables)

    @property
    def experiments(self) -> list[Experiment]:
        return _flatten(self.experiment_tables)

    @property
    def observables(self) -> list[Observable]:
        return _flatten(self.observable_tables)

    @property
    def measurements(self) -> list[Measurement]:
        return _flatten(self.measurement_tables)

    @property
    def parameters(self) -> list[Parameter]:
        return _flatten(self.parameter_tables)

    @property
    def mappings(self) -> list[Mapping]:
        return _flatten(self.mapping_tables)

    @classmethod
    def from_yaml(
        cls, source: Path | str | dict[str, Any], base_path: Path | None = None
    ) -> Problem:
        path = None if isinstance(source, dict) else Path(source)
        data = source if isinstance(source, dict) else load_yaml(Path(source))
        root = base_path or (path.parent if path else Path.cwd())
        problem = cls(
            ProblemConfig(
                str(data["format_version"]),
                Path(path.name) if path else None,
                root,
                data.get("id"),
                data.get("extensions") or {},
            )
        )
        for sid, spec in data["model_files"].items():
            if spec.get("language", "sbml").lower() != "sbml":
                raise ValueError(f"Unsupported PEtab model language for '{sid}'")
            location = Path(spec["location"])
            problem.models.append(Model(sid, read_sbml_file(root / location), location))
        for kind in _KINDS:
            for filename in data.get(f"{kind}_files") or []:
                content = (root / filename).read_text(encoding="utf-8-sig")
                rows = petab.read_table(filename, content)
                try:
                    entries = _elements(kind, rows)
                except (KeyError, ValueError) as error:
                    raise ValueError(
                        f"Invalid PEtab table '{filename}': {error}"
                    ) from error
                getattr(problem, f"{kind}_tables").append(
                    Table(entries, Path(filename))
                )
        return problem

    def to_files(self, base_path: Path) -> None:
        data: dict[str, Any] = {
            "format_version": self.config.format_version,
            "model_files": {
                m.model_id: {"location": m.rel_path.as_posix(), "language": "sbml"}
                for m in self.models
            },
        }
        if self.config.id:
            data["id"] = self.config.id
        if self.config.extensions:
            data["extensions"] = {
                key: value.model_dump(mode="json", by_alias=True, exclude_none=True)
                if hasattr(value, "model_dump")
                else value
                for key, value in self.config.extensions.items()
            }
        tables = {}
        for kind in _KINDS:
            for table in getattr(self, f"{kind}_tables"):
                if table.rel_path is not None:
                    name = table.rel_path.as_posix()
                    data.setdefault(f"{kind}_files", []).append(name)
                    tables[name] = [
                        row for item in table.elements for row in _rows(item)
                    ]
        manifest, contents = petab.render(data, tables)
        output = [
            *contents.items(),
            *((m.rel_path, m.xml) for m in self.models),
            (self.config.filepath or Path("problem.yaml"), manifest),
        ]
        paths: dict[Path, str] = {}
        for name, text in output:
            path = (base_path / name).resolve()
            if not path.is_relative_to(base_path.resolve()) or (
                path in paths and paths[path] != text
            ):
                raise ValueError(f"Invalid or conflicting PEtab output path '{name}'")
            paths[path] = text
        for path, text in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")


PetabProblem = Problem
