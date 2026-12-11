"""The helpers which moved from roadrunner to the engine core, against their records.

Every test computes a result on the engine core and compares it with the
record of roadrunner taken before the switch and the reference of the core
next to it, with the rule of `tests.before_switch`. A quantity which involves
no integration (a value the SBML states or an initial assignment computes, a
tolerance, a setting) is the reference of the core exactly, by the native
rule whatever the version of sbmlsim-core (`EXACT`).
"""

from __future__ import annotations

import dataclasses
import math
import pickle
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim import resources
from sbmlsim.model import AbstractModel, SBMLModel
from sbmlsim.model.model_sbml import load_model
from sbmlsim.project import Project
from sbmlsim.sensitivity.parameters import parameters_from_sbml
from sbmlsim.simulation import Change, Dimension, Scan, Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.scales import typical_scales
from tests.before_switch import RECORDS, array, beyond, record, same_core
from tests.project_toy import PROJECT as TOY
from tests.simulator.models import sbml
from tests.simulator.test_scales import DRUG

pytest.importorskip("sbmlsim_core")

#: the native rule against the reference of the core, also with another
#: version of sbmlsim-core than the recorded one: the quantities which involve
#: no integration are the same doubles
EXACT = True

ROOT = Path(__file__).resolve().parents[1]

#: the packaged models of the records, by their names in them
PACKAGED: dict[str, Path] = {
    "repressilator": Path(resources.REPRESSILATOR_SBML),
    "demo": Path(resources.DEMO_SBML),
    "midazolam": Path(resources.MIDAZOLAM_SBML),
    "hctz": Path(resources.HCTZ_SBML),
}
#: the models of the records: the packaged ones and the variants of the toy project
MODELS: dict[str, Path] = {
    **PACKAGED,
    **{f"toy/{variant}": Path(path) for variant, path in TOY.variants.items()},
}
#: the simulations of the scales of the packaged models: end and pre-initialization
SCALES: dict[str, tuple[float, dict[str, float]]] = {
    "repressilator": (100.0, {}),
    "demo": (100.0, {}),
    "midazolam": (24 * 60.0, {"PODOSE_mid": 10.0}),
    "hctz": (24 * 60.0, {"PODOSE_hctz": 25.0}),
}


def _settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Get settings of a simulator as a record states them, `repr` for an object."""
    return {
        key: {"__repr__": repr(value)} if not isinstance(value, float) else value
        for key, value in settings.items()
    }


@pytest.mark.parametrize("name", list(MODELS))
def test_a_model_loads_in_the_engine_core_as_recorded(name: str) -> None:
    """`load_model` without an engine is the engine core: values, states, tolerances."""
    data = record("models.json")["data"]
    recorded, core = data[name], data[name]["core"]
    model = load_model(MODELS[name])
    assert isinstance(model, SBMLModel)
    assert model.state_ids() == recorded["state_ids"] == core["state_ids"]
    assert sorted(model.default_selections()) == core["default_selections"]
    values = {sid: model.loaded_value(sid) for sid in recorded["values"]}
    assert set(values) == set(core["values"])
    ids = list(recorded["values"])
    got = [values[sid] for sid in ids]
    rr = [recorded["values"][sid] for sid in ids]
    ref = [core["values"][sid] for sid in ids]
    assert beyond(got, rr, ref, native=EXACT) <= 1.0

    simulator = Simulator(n_workers=1)
    assert _settings(simulator.integrator_settings) == data["settings"]
    loaded = simulator.load(MODELS[name])
    assert isinstance(loaded, SBMLModel)
    frame = loaded.tolerances()
    tolerances = dict(zip(frame["sid"], frame["absolute_tolerance"], strict=True))
    assert list(tolerances) == list(recorded["tolerances"]) == list(core["tolerances"])
    states = list(tolerances)
    assert (
        beyond(
            [tolerances[sid] for sid in states],
            [recorded["tolerances"][sid] for sid in states],
            [core["tolerances"][sid] for sid in states],
            native=EXACT,
        )
        <= 1.0
    )


@pytest.mark.parametrize("variant", list(TOY.variants))
def test_a_variant_of_a_project_loads_in_the_engine_core_as_recorded(
    variant: str,
) -> None:
    """`Project.load_model` gives the values `Project.load_roadrunner` gave."""
    recorded = record("models.json")["data"]["Project.load_roadrunner toy"][variant]
    model = TOY.load_model(variant)
    assert isinstance(model, SBMLModel)
    ids = list(recorded)
    assert (
        beyond(
            [model.loaded_value(sid) for sid in ids],
            [recorded[sid]["value"] for sid in ids],
            [recorded[sid]["core"] for sid in ids],
            native=EXACT,
        )
        <= 1.0
    )


@pytest.mark.parametrize("name", list(MODELS))
def test_the_parameters_of_a_model_are_the_recorded_ones(name: str) -> None:
    """The same parameters in the same order, the values of the engine core."""
    recorded = record("parameters.json")["data"][name]
    path = MODELS[name]
    tables = {
        "default": parameters_from_sbml(path),
        "every": parameters_from_sbml(path, exclude_na=False, exclude_zero=False),
        "without_derived": parameters_from_sbml(path, exclude_derived=True),
    }
    for options, table in tables.items():
        rows = recorded[options]
        assert [(p.uid, p.name, p.unit) for p in table] == [
            (row["uid"], row["name"], row["unit"]) for row in rows
        ], options
        assert (
            beyond(
                [p.value for p in table],
                [row["value"] for row in rows],
                [row["core"] for row in rows],
                native=EXACT,
            )
            <= 1.0
        ), options


def _scales_agree(got: dict[str, float], recorded: dict[str, Any]) -> None:
    """Check scales against the scales of roadrunner and of the default engine."""
    roadrunner, core = recorded["roadrunner"], recorded["default"]
    assert list(got) == list(roadrunner) == list(core)
    states = list(got)
    assert (
        beyond(
            [got[sid] for sid in states],
            [roadrunner[sid] for sid in states],
            [core[sid] for sid in states],
            native=same_core("scales.json"),
        )
        <= 1.0
    )


@pytest.mark.parametrize("name", list(SCALES))
def test_the_scales_of_a_packaged_model_are_the_recorded_ones(name: str) -> None:
    """The states of the engine core, every scale of a simulation of the core."""
    data = record("scales.json")["data"]
    simulator = Simulator(n_workers=1)
    assert _settings(simulator.integrator_settings) == data["settings"]["default"]
    end, preinit = SCALES[name]
    scales = typical_scales(
        simulator,
        AbstractModel(source=PACKAGED[name]),
        Simulation(end=end, preinit_changes=dict(preinit)),
    )
    _scales_agree(scales, data[name]["scales"])


def test_the_scales_of_the_test_model_are_the_recorded_ones() -> None:
    """The dose, the dose and its scan, and no dose of `tests/simulator/test_scales.py`."""
    recorded = record("scales.json")["data"]["test_scales.DRUG"]["scales"]
    model = AbstractModel(source=sbml(DRUG))
    dose = Simulation(end=5, changes=[Change(0, {"[drug]": 1e-6})])
    scan = Scan(dose, [Dimension("d", values={"[drug]": np.array([1e-6, 3e-6])}, at=0)])
    cases = {
        "dose": [dose],
        "dose_and_scan": [dose, scan],
        "no_dose": [Simulation(end=5)],
    }
    for case, simulations in cases.items():
        scales = typical_scales(Simulator(n_workers=1), model, simulations)
        _scales_agree(
            scales,
            {label: recorded[label][case] for label in ("roadrunner", "default")},
        )


@pytest.mark.parametrize(
    ("name", "reference"),
    [
        ("hctz", "examples.panels.hctz:PROJECT"),
        ("hctz_variants", "examples.panels.hctz_variants:PROJECT_VARIANTS"),
    ],
)
def test_the_tolerances_of_a_panel_bundle_are_the_recorded_ones(
    name: str, reference: str
) -> None:
    """The settings and the tolerance of every state of every model of a bundle."""
    from sbmlsim.serve.export import build_bundle
    from sbmlsim.serve.runner import ModelRegistry

    recorded = record("panels.json")["data"][name]
    bundle = build_bundle(ModelRegistry.of({"hctz": reference}), "hctz", stamped=False)
    models = bundle.content["models"]
    assert sorted(models) == sorted(recorded)
    for key, model in models.items():
        expected = recorded[key]
        assert model["variant"] == expected["variant"]
        assert model["settings"] == expected["settings"]
        got = model["absolute_tolerances"]
        rr, core = expected["absolute_tolerances"], expected["core"]
        assert list(got) == list(rr) == list(core)
        states = list(got)
        assert (
            beyond(
                [got[sid] for sid in states],
                [rr[sid] for sid in states],
                [core[sid] for sid in states],
                native=EXACT,
            )
            <= 1.0
        ), key


@pytest.mark.parametrize("name", ["project_toy", "credibility_toy"])
def test_a_dump_of_verify_is_the_recorded_one(name: str, tmp_path: Path) -> None:
    """A dump runs on the engine core, every result as recorded."""
    from sbmlsim.verify.cli import verify

    recorded = record("verify.json")["data"][name]
    core = recorded["core"]
    out = tmp_path / "dump.pkl"
    command = ["dump", "--project", f"tests.{name}:PROJECT", "--root", str(ROOT)]
    assert verify([*command, "--out", str(out)]) == 0
    with out.open("rb") as f:
        dump = pickle.load(f)
    assert dump["order"] == recorded["order"] == core["order"]
    assert sorted(dump["errors"]) == recorded["errors"] == core["errors"] == []
    assert dump["simulator"] == core["simulator"]
    results = {"|".join(key): value for key, value in dump["results"].items()}
    assert sorted(results) == sorted(recorded["results"]) == sorted(core["results"])
    native = same_core("verify.json")
    for key, (dims, values) in results.items():
        expected = recorded["results"][key]
        assert list(dims) == expected["dims"] == core["results"][key]["dims"]
        rr = array(expected["values"])
        magnitude = float(np.max(np.abs(rr), initial=0.0))
        assert (
            beyond(
                values,
                rr,
                core["results"][key]["values"],
                native=native,
                magnitude=magnitude,
            )
            <= 1.0
        ), key
    # the record writes a range, a tuple, as a list
    ranges = {
        sid: {mapping: list(bounds) for mapping, bounds in mappings.items()}
        for sid, mappings in dump["ranges"].items()
    }
    assert ranges == recorded["ranges"] == core["ranges"]


@pytest.fixture(scope="module")
def battery_projects(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Project]:
    """Get the projects of the battery record by their names in it.

    The toy credibility package with its adopted fit, fitted as the record
    fitted it (`CREDIBILITY_FIT`).
    """
    from sbmlsim import run
    from tests.credibility.conftest import CREDIBILITY_FIT
    from tests.credibility_toy import PROJECT as CREDIBILITY

    out = tmp_path_factory.mktemp("credibility") / "out"
    run.execute("fit", CREDIBILITY_FIT, out, workers=1)
    credibility = CREDIBILITY.replace(
        fits_dir=out / "fits", adopted=out / "adopted.json"
    )
    return {"project_toy": TOY, "credibility_toy": credibility}


@pytest.mark.parametrize("name", ["project_toy", "credibility_toy"])
def test_the_battery_is_the_recorded_one(
    name: str, battery_projects: dict[str, Project]
) -> None:
    """The battery on the engine core: every check but the retired one as recorded.

    The statuses, the cases, the places and the statements of the checks are
    the ones of roadrunner, their largest deviations and the sections of the
    hook within the rule; `cross_simulator` is retired. Every simulation of
    every variant is the one of the record, the parameters exactly.
    """
    from sbmlsim.credibility.battery import (
        BatteryRun,
        battery_settings_of,
        read_build,
        run_battery,
    )

    recorded = record("battery.json")["data"][name]
    project = battery_projects[name]
    battery = run_battery(project)
    results = {r.check.id: r for r in battery.results}
    expected = {
        r["check"]: r
        for r in recorded["battery"]["results"]
        # the check of the second simulator left the battery in 0.61
        if r["check"] != "cross_simulator"
    }
    assert list(results) == list(expected)
    for check, result in results.items():
        want = expected[check]
        assert result.status.value == want["status"], check
        assert result.cases == want["cases"], check
        assert result.at == want["at"], check
        assert list(result.problems) == want["problems"], check
        assert result.statement == want["statement"], check
        largest = math.nan if want["largest"] is None else want["largest"]
        assert beyond([result.largest], [largest], [largest], native=False) <= 1.0
    sections = battery.sections.get("doses", [])
    recorded_sections = recorded["battery"]["sections"].get("doses", [])
    assert [(d["variant"], d["case"]) for d in sections] == [
        (d["variant"], d["case"]) for d in recorded_sections
    ]
    ends = [d["end"] for d in recorded_sections]
    got = [d["end"] for d in sections]
    assert beyond(got, ends, ends, native=False) <= 1.0
    # the settings of the record are the ones of the battery but the retired
    # ones; the seed of the draws of distrib is newer than the
    # record, whose models draw nothing
    settings = dataclasses.asdict(battery_settings_of(project, project.battery_hook()))
    assert settings.pop("seed") is None
    retired = {"cross_simulator", "engines", "compile_timeout", "integrator"}
    assert settings == {
        key: value for key, value in recorded["settings"].items() if key not in retired
    }

    native = same_core("battery.json")
    hook = project.battery_hook()
    run_settings = battery_settings_of(project, hook)
    assert sorted(recorded["runs"]) == sorted(project.variants)
    for variant, path in project.variants.items():
        run = BatteryRun(read_build(variant, path, hook), run_settings)
        runs = recorded["runs"][variant]
        assert run.columns == runs["columns"]
        assert run.values == runs["parameters"]
        simulations = dict(run.results())
        assert list(simulations) == list(runs["simulations"])
        for label, values in simulations.items():
            simulation = runs["simulations"][label]
            rr = array(simulation["values"])
            assert (
                beyond(
                    values[simulation["rows"]],
                    rr,
                    simulation["core"],
                    native=native,
                    magnitude=float(np.max(np.abs(rr), initial=0.0)),
                )
                <= 1.0
            ), (variant, label)


def test_the_battery_of_a_hierarchical_variant_is_the_recorded_one() -> None:
    """The plausibility reads the flattened model, as the battery of 0.59 did.

    The variant has a submodel with a compartment, a parameter and a negative
    species, which the flattened model names `sub__Cs`, `sub__kp` and
    `sub__S`; the check finds the species of the submodel.
    """
    from sbmlsim.credibility.battery import (
        BatteryRun,
        battery_settings_of,
        read_build,
        run_battery,
    )
    from sbmlsim.credibility.verification import PLAUSIBILITY

    recorded = record("battery_comp.json")["data"]
    path = RECORDS / "battery_comp.xml"
    project = Project(name="comp", root=RECORDS, variants={"default": path})
    run = BatteryRun(read_build("default", path), battery_settings_of(project, None))
    model = run.model
    assert {c: model.value(c) for c in run.compartments} == recorded["compartments"]
    assert run.values == recorded["parameters"]
    assert {s: model.value(s) for s in run.floating} == recorded["floating"]
    result = run_battery(project, rebuild=False).result(PLAUSIBILITY)
    assert result.to_dict() == recorded["plausibility"]
