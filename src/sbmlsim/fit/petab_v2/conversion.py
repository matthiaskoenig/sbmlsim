"""Convert single-model PEtab v1 problems and reference simulations to v2.

The Rust table reader preserves identifiers and numeric literals as text.
Measurements and simulations use the same mapping from pairs of conditions
to experiment IDs. Visualization files and optimizer initialization settings
are outside the simulation and likelihood definition.
"""

from __future__ import annotations

import math
import re
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from sbmlsim_core import petab

SIMULATIONS_FILE = "simulations.tsv"
SIMULATION = "simulation"
MEASUREMENT = "measurement"

type Row = dict[str, str]
type Pair = tuple[str, str]


def _read(paths: Sequence[Path]) -> list[Row]:
    """Read tables in manifest order without coercing identifiers to numbers."""
    return [
        row
        for path in paths
        for row in petab.read_table(path.name, path.read_text(encoding="utf-8-sig"))
    ]


def _input(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    config = petab.read_manifest(path.read_text(encoding="utf-8"))
    if str(config.get("format_version", "")).split(".")[0] != "1":
        raise ValueError(f"Expected a PEtab v1 problem in '{path}'.")
    problems = config.get("problems", [])
    if len(problems) != 1 or len(problems[0].get("sbml_files", [])) != 1:
        raise ValueError(
            "Conversion supports one PEtab v1 problem with a single SBML model."
        )
    problem = problems[0]
    unsupported = set(problem) - {
        "sbml_files",
        "measurement_files",
        "observable_files",
        "condition_files",
        "visualization_files",
    }
    unsupported |= set(config) - {"format_version", "problems", "parameter_file"}
    if unsupported:
        raise ValueError(
            f"Unsupported PEtab v1 extensions or problem fields: {sorted(unsupported)}"
        )
    return config, problem


def _pair(row: Row) -> Pair:
    if not row.get("simulationConditionId"):
        raise ValueError("Missing simulationConditionId in PEtab v1 table.")
    pre = row.get("preequilibrationConditionId", "")
    return ("" if pre.lower() == "nan" else pre, row["simulationConditionId"])


def _experiment(pair: Pair) -> str:
    pre, sim = pair
    return f"experiment__{pre}___{sim}" if pre else f"experiment____{sim}"


def _observables(rows: list[Row]) -> None:
    for row in rows:
        transform = row.pop("observableTransformation", "") or "lin"
        noise = row.get("noiseDistribution") or "normal"
        if transform not in {"lin", "log", "log10"} or noise not in {
            "normal",
            "laplace",
        }:
            raise ValueError(
                f"Unsupported observable transformation or noise distribution: {transform}, {noise}"
            )
        row["noiseDistribution"] = noise if transform == "lin" else "log-" + noise
        if transform == "log10":
            row["noiseFormula"] = f"log(10) * ({row['noiseFormula']})"
        for kind in ("observable", "noise"):
            pattern = rf"\b{kind}Parameter(\d+)_{re.escape(row['observableId'])}\b"
            indices = sorted(
                {int(index) for index in re.findall(pattern, row[kind + "Formula"])}
            )
            if indices != list(range(1, len(indices) + 1)):
                raise ValueError(
                    f"Nonconsecutive {kind} placeholders for '{row['observableId']}'."
                )
            row[kind + "Placeholders"] = ";".join(
                f"{kind}Parameter{i}_{row['observableId']}" for i in indices
            )


def _parameters(rows: list[Row]) -> None:
    for row in rows:
        scale = row.pop("parameterScale", "lin")
        if scale not in {"lin", "log", "log10"}:
            raise ValueError(f"Unsupported parameter scale '{scale}'.")
        estimate = row["estimate"].lower()
        if estimate not in {"true", "false", "0", "1", "0.0", "1.0"}:
            raise ValueError(f"Invalid parameter estimate '{estimate}'.")
        row["estimate"] = "true" if estimate in {"1", "true", "1.0"} else "false"
        # v2 has a prior on the parameter, separate from optimizer initialization.
        row.pop("initializationPriorType", None)
        row.pop("initializationPriorParameters", None)
        prior = row.pop("objectivePriorType", "") or row.pop("priorType", "")
        values = row.pop("objectivePriorParameters", "") or row.pop(
            "priorParameters", ""
        )
        if not prior:
            continue
        if prior.startswith("parameterScale"):
            prior = prior.removeprefix("parameterScale").lower()
            if scale != "lin":
                if prior not in {"normal", "laplace"}:
                    raise ValueError(f"Unsupported {scale} scale prior '{prior}'.")
                if scale == "log10":
                    values = ";".join(
                        str(float(v) * math.log(10)) for v in values.split(";")
                    )
                prior = "log-" + prior
        prior = {"logNormal": "log-normal", "logLaplace": "log-laplace"}.get(
            prior, prior
        )
        if prior not in {"normal", "laplace", "log-normal", "log-laplace", "uniform"}:
            raise ValueError(f"Unsupported PEtab v1 prior '{prior}'.")
        row.update(priorDistribution=prior, priorParameters=values)


def _conditions(rows: list[Row]) -> tuple[set[str], list[Row]]:
    ids: set[str] = set()
    changes = []
    for row in rows:
        sid = row["conditionId"]
        if sid in ids:
            raise ValueError(f"Duplicate PEtab condition '{sid}'.")
        ids.add(sid)
        for key, value in row.items():
            if (
                key not in {"conditionId", "conditionName"}
                and value
                and value.lower() != "nan"
            ):
                changes.append(
                    {"conditionId": sid, "targetId": key, "targetValue": value}
                )
    return ids, changes


def _measurements(rows: list[Row], *, experiments: bool) -> list[Row]:
    """Keep row order and placeholders, replacing v1 condition columns."""
    result = []
    for row in rows:
        pair = _pair(row)
        converted = {
            k: v
            for k, v in row.items()
            if k not in {"preequilibrationConditionId", "simulationConditionId"}
        }
        if "experimentId" in converted:
            converted["originalExperimentId"] = converted.pop("experimentId")
        converted["experimentId"] = _experiment(pair) if experiments else ""
        result.append(converted)
    return result


def _periods(rows: list[Row], ids: set[str], changes: list[Row]) -> list[Row]:
    periods = []
    changed = {r["conditionId"] for r in changes}
    pairs = list(dict.fromkeys(map(_pair, rows)))
    for pre, sim in pairs:
        for sid in (pre, sim):
            if sid and sid not in ids:
                raise ValueError(f"Unknown condition '{sid}'.")
        for time, condition in (("-inf", pre), ("0", sim)):
            if condition:
                periods.append(
                    {
                        "experimentId": _experiment((pre, sim)),
                        "time": time,
                        "conditionId": condition if condition in changed else "",
                    }
                )
    if len({_experiment(pair) for pair in pairs}) != len(pairs):
        raise ValueError("Ambiguous experiment identifiers for PEtab conditions.")
    if not changes and len(pairs) == 1 and not pairs[0][0]:
        return []
    return periods


def convert_v1(
    yaml_file: Path, output_dir: Path, simulation_files: Sequence[Path] = ()
) -> Path | None:
    """Write a v2 problem and return its optional reference simulation path.

    The destination must be absent or empty. Multiple models and unsupported
    transformations or priors raise ValueError before any output is written.
    """
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ValueError(f"Output directory '{output_dir}' is not empty.")
    source, problem = _input(yaml_file)
    root = yaml_file.parent
    model = root / problem["sbml_files"][0]
    if not model.is_file():
        raise FileNotFoundError(model)
    config: dict[str, Any] = {
        "format_version": "2.0.0",
        "model_files": {"model": {"location": model.name, "language": "sbml"}},
    }
    tables: dict[str, list[Row]] = {}
    for kind in ("parameter", "observable", "condition", "measurement"):
        names = (
            [source["parameter_file"]]
            if kind == "parameter"
            else problem.get(kind + "_files", [])
        )
        tables[kind] = _read([root / name for name in names])
        if not tables[kind] and kind != "condition":
            raise ValueError(f"No {kind} rows in '{yaml_file}'.")
    _parameters(tables["parameter"])
    _observables(tables["observable"])
    ids, changes = _conditions(tables["condition"])
    tables["condition"] = changes
    periods = _periods(tables["measurement"], ids, changes)
    tables["experiment"] = periods
    tables["measurement"] = _measurements(
        tables["measurement"], experiments=bool(periods)
    )
    contents = {}
    for kind, rows in tables.items():
        if rows:
            filename = kind + "s.tsv"
            config[kind + "_files"] = [filename]
            contents[filename] = rows
    manifest, files = petab.render(config, contents)
    if simulation_files:
        rows = _measurements(_read(simulation_files), experiments=bool(periods))
        for row in rows:
            row[MEASUREMENT] = row.pop(SIMULATION)
        _, result = petab.render(
            {"format_version": "2.0.0", "measurement_files": [SIMULATIONS_FILE]},
            {SIMULATIONS_FILE: rows},
        )
        header, body = result[SIMULATIONS_FILE].split("\n", 1)
        files[SIMULATIONS_FILE] = (
            "\t".join(
                SIMULATION if field == MEASUREMENT else field
                for field in header.split("\t")
            )
            + "\n"
            + body
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(model, output_dir / model.name)
    for name, text in files.items():
        (output_dir / name).write_text(text, encoding="utf-8")
    (output_dir / yaml_file.name).write_text(manifest, encoding="utf-8")
    return output_dir / SIMULATIONS_FILE if simulation_files else None


def convert_simulations(
    yaml_file: Path, simulation_files: Sequence[Path]
) -> pd.DataFrame:
    """Assign the v2 experiment identifiers to v1 reference simulations."""
    _, problem = _input(yaml_file)

    def table(kind: str) -> list[Row]:
        return _read(
            [yaml_file.parent / name for name in problem.get(kind + "_files", [])]
        )

    ids, changes = _conditions(table("condition"))
    periods = _periods(table("measurement"), ids, changes)
    rows = _measurements(_read(simulation_files), experiments=bool(periods))
    return _frame(rows)


def _frame(rows: list[Row]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    for name in ("time", MEASUREMENT, SIMULATION):
        if name in frame:
            frame[name] = frame[name].astype(float)
    return frame


def measurement_table(directory: Path) -> pd.DataFrame:
    """Read the v2 measurements in manifest order."""
    files = sorted(directory.glob("*.yaml"))
    if not files:
        raise ValueError(f"The directory '{directory}' has no YAML file.")
    config = petab.read_manifest(files[0].read_text(encoding="utf-8"))
    names = config.get("measurement_files")
    if not names:
        raise ValueError(f"The problem '{files[0]}' has no measurement table.")
    return _frame(_read([directory / name for name in names]))
