"""The population SBML of a population panel and the scores of its patients."""

import re
import threading
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import libsbml
import numpy as np
import pytest

from examples.panels.population import PROJECT, RISK
from examples.panels.population_model import MODEL_PATH
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.panel import (
    DRAW_PREFIX,
    App,
    Knob,
    PanelChange,
    PanelScalar,
    PopulationPanel,
)
from sbmlsim.population import Measured
from sbmlsim.population.compiler import evaluate_population
from sbmlsim.population.symbols import KNOWN_SYMBOL
from sbmlsim.project import Project
from sbmlsim.serve import population as population_module
from sbmlsim.serve.augment import KNOB_PREFIX
from sbmlsim.serve.population import (
    KNOWN_PREFIX,
    SCORE_PREFIX,
    PopulationModel,
    PopulationResult,
    population_sbml,
    population_scores,
    scalar_times,
    scalar_units,
)
from sbmlsim.serve.runner import (
    UNITLESS,
    KnobValueError,
    ModelBusy,
    ModelRegistry,
    PanelRunner,
    UnknownKnob,
    UnknownPanel,
)
from sbmlsim.simulation import Dimension, Scan, Simulation
from sbmlsim.simulation.sampling import designs
from sbmlsim.simulation.sampling.distributions import Normal as SamplingNormal
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.formula import (
    ScalarScope,
    compile_formula,
    scalar_tree,
    scalar_values,
)

#: the ulps an elementary function of the engine may differ from numpy's
FUNCTION_ULPS = 4


def _sbml() -> str:
    """Get the SBML of the toy as sbmlsim loads it."""
    return PROJECT.load_model("population").sbml


def _population(panel: PopulationPanel = RISK) -> PopulationModel:
    """Get the population SBML of a panel on the toy."""
    return population_sbml(_sbml(), panel, "population")


def _errors(doc: libsbml.SBMLDocument) -> list[str]:
    """Get the messages of the errors of a document, without its warnings."""
    return [
        doc.getError(k).getMessage()
        for k in range(doc.getNumErrors())
        if doc.getError(k).getSeverity() >= libsbml.LIBSBML_SEV_ERROR
    ]


def _ulps(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Get the distance of two arrays of positive doubles in units of the last place."""
    return np.abs(
        np.asarray(a, dtype=np.float64).view(np.int64)
        - np.asarray(b, dtype=np.float64).view(np.int64)
    )


def test_the_population_sbml_is_valid() -> None:
    """The SBML reads without errors and carries the parameters and assignments."""
    population = _population()
    assert re.fullmatch(r"population-[0-9a-f]{12}", population.key)
    assert population.key.endswith(population.sha256[:12])
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(population.sbml)
    assert _errors(doc) == []
    doc.checkConsistency()
    assert _errors(doc) == []
    model: libsbml.Model = doc.getModel()

    assert population.scores == tuple(f"{SCORE_PREFIX}{k}" for k in range(5))
    # the knobs a formula reads, in the order of the knobs; the resection is
    # read by no formula, it sets its target alone
    assert dict(population.knobs) == {
        knob: f"{KNOB_PREFIX}{knob}" for knob in ("bw", "age", "liver_volume")
    }
    assert dict(population.known) == {
        KNOWN_SYMBOL.format("liver_volume"): f"{KNOWN_PREFIX}liver_volume"
    }
    assert dict(population.draws) == {
        name: f"{DRAW_PREFIX}{name}"
        for name in ("FUPTAKE", "PVKG", "LIVVOLKG", "LIVBFKG")
    }
    values = {
        **dict.fromkeys(population.scores, 0.0),
        f"{KNOB_PREFIX}bw": 75.0,
        f"{KNOB_PREFIX}age": 50.0,
        f"{KNOB_PREFIX}liver_volume": 1500.0,
        f"{KNOWN_PREFIX}liver_volume": 0.0,
    }
    for sid, value in values.items():
        parameter: libsbml.Parameter = model.getParameter(sid)
        assert parameter is not None, sid
        assert parameter.getConstant()
        assert parameter.getUnits() == "dimensionless"
        assert parameter.getValue() == value
    for sid in (*population.draws.values(), *RISK.population.targets):
        assert model.getInitialAssignmentBySymbol(sid) is not None, sid
        assert model.getElementBySId(sid) is not None
    # the target which had an initial assignment has one, the population's
    assert model.getNumInitialAssignments() == len(
        {*population.draws.values(), *RISK.population.targets, "plasma", "C"}
    )
    # one SBML, one key
    assert _population() == population


def _engine_curves(
    population: PopulationModel,
    panel: PopulationPanel,
    path: Path,
    scores: np.ndarray,
    knobs: Mapping[str, float | None],
    selections: list[str],
    *,
    resection: float = 0.5,
    times: Sequence[float] = (0.0, 15.0),
) -> dict[str, np.ndarray]:
    """Simulate the patients on the population SBML, `(patients, rows)` each.

    The scores, the knobs, the flags and the targets of the knobs are set
    before the initialization, as the service sets them.
    """
    path.write_text(population.sbml, encoding="utf-8")
    simulator = Simulator(n_workers=1)
    model = simulator.load(path)
    assert isinstance(model, SBMLModel)
    model.set_selections(["time", *selections])
    defaults = panel.compiled().defaults
    preinit: dict[str, float] = {}
    for knob, sid in population.knobs.items():
        value = knobs.get(knob)
        preinit[sid] = defaults[knob] if value is None else float(value)
    for symbol, sid in population.known.items():
        knob = symbol.removeprefix(KNOWN_SYMBOL.format(""))
        preinit[sid] = 0.0 if knobs.get(knob) is None else 1.0
    preinit["BW"] = preinit[population.knobs["bw"]]
    preinit["resection_rate"] = resection
    simulation = Simulation(end=times[-1], times=list(times), preinit_changes=preinit)
    patients = Dimension(
        "patient",
        values={sid: scores[:, k] for k, sid in enumerate(population.scores)},
    )
    result = simulator.run(model, Scan(simulation, [patients]), progress=False)
    return {s: np.asarray(result.ds[s].values, dtype=float) for s in selections}


def _engine_values(
    population: PopulationModel,
    panel: PopulationPanel,
    path: Path,
    scores: np.ndarray,
    knobs: Mapping[str, float | None],
    selections: list[str],
) -> dict[str, np.ndarray]:
    """Simulate the patients on the population SBML and get the first row."""
    curves = _engine_curves(population, panel, path, scores, knobs, selections)
    return {s: curve[:, 0] for s, curve in curves.items()}


@pytest.mark.parametrize("liver_volume", [None, 1700.0])
def test_the_engine_computes_the_draws_of_the_reference(
    liver_volume: float | None, tmp_path: Path
) -> None:
    """The initial assignments of the engine are the formulas of the compiler."""
    population = _population()
    scores = population_scores(RISK)[:4]
    knobs = {"bw": 80.0, "age": 60.0, "liver_volume": liver_volume}
    targets = list(RISK.population.targets)
    engine = _engine_values(
        population,
        RISK,
        tmp_path / "population.xml",
        scores,
        knobs,
        [*population.draws.values(), *targets],
    )
    compiled = RISK.compiled()
    reference = evaluate_population(compiled, knobs, scores)
    for name in ("LIVVOLKG", "LIVBFKG"):
        np.testing.assert_array_equal(engine[population.draws[name]], reference[name])
    # a log-normal reads `exp`, an elementary function of the engine and of numpy
    for name in ("FUPTAKE", "PVKG"):
        drawn = engine[population.draws[name]]
        assert (_ulps(drawn, reference[name]) <= FUNCTION_ULPS).all(), name

    # the targets from the draws of the engine, the knobs and the constants
    sbml_model = SBMLModel(_sbml())
    constants = {s: np.float64(sbml_model.value(s)) for s in compiled.model_symbols}
    drawn = {name: engine[sid] for name, sid in population.draws.items()}
    symbols: dict[str, Any] = {
        **{
            k: np.float64(compiled.defaults[k] if v is None else v)
            for k, v in knobs.items()
        },
        **drawn,
        **constants,
    }
    for target, formula in compiled.targets.items():
        f = compile_formula(formula)
        expected = f.evaluate_array([symbols[s] for s in f.symbols], 4)
        np.testing.assert_array_equal(engine[target], expected, err_msg=target)


def test_two_measured_coordinates_load_as_acyclic_sbml(tmp_path: Path) -> None:
    """Measured coordinates of one normal read no draw, so the SBML has no cycle."""
    knob = Knob(
        id="liver_flow",
        label="liver blood flow",
        unit="ml/min",
        min=500.0,
        max=3000.0,
        default=1500.0,
        optional=True,
    )
    population = RISK.population.model_copy(
        update={
            "measured": (
                *RISK.population.measured,
                Measured(name="LIVBFKG", value="liver_flow / bw", cv=0.1),
            )
        }
    )
    panel = PopulationPanel.model_validate(
        {
            **RISK.model_dump(),
            "knobs": (*RISK.knobs, knob),
            "population": population,
        }
    )
    model = _population(panel)
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(model.sbml)
    doc.checkConsistency()
    assert _errors(doc) == []
    knobs = {"bw": 70.0, "age": 40.0, "liver_volume": 1400.0, "liver_flow": 1600.0}
    scores = population_scores(panel)[:4]
    engine = _engine_values(
        model,
        panel,
        tmp_path / "population.xml",
        scores,
        knobs,
        list(model.draws.values()),
    )
    reference = evaluate_population(panel.compiled(), knobs, scores)
    for name in ("LIVVOLKG", "LIVBFKG"):
        np.testing.assert_array_equal(engine[model.draws[name]], reference[name])


def test_a_derived_target_is_an_initial_assignment_of_its_knobs(
    tmp_path: Path,
) -> None:
    """A derived target of the simulation is computed from the knobs it reads."""
    uptake = Knob(id="uptake", label="uptake", min=0.1, max=1.0, default=0.3)
    panel = PopulationPanel.model_validate(
        {
            **RISK.model_dump(),
            "knobs": (*RISK.knobs, uptake),
            "simulation": RISK.simulation.model_copy(
                update={"derived": {"kup": "uptake*bw/75"}}
            ),
        }
    )
    population = _population(panel)
    # the knob which only the derived target reads has its parameter
    assert population.knobs["uptake"] == f"{KNOB_PREFIX}uptake"
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(population.sbml)
    assignment = doc.getModel().getInitialAssignmentBySymbol("kup")
    assert libsbml.formulaToL3String(assignment.getMath()) == (
        f"{KNOB_PREFIX}uptake * {KNOB_PREFIX}bw / 75"
    )
    knobs = {"bw": 80.0, "age": 60.0, "liver_volume": None, "uptake": 0.45}
    engine = _engine_values(
        population,
        panel,
        tmp_path / "population.xml",
        population_scores(panel)[:4],
        knobs,
        ["kup", "DOSE", "plasma", population.draws["PVKG"]],
    )
    formula = compile_formula("uptake*bw/75")
    expected = formula.evaluate_array(
        [np.asarray(knobs[s], dtype=np.float64) for s in formula.symbols], 4
    )
    np.testing.assert_array_equal(engine["kup"], expected)
    # the fixed dose of the model, into the drawn plasma volume of the weight
    np.testing.assert_array_equal(engine["DOSE"], np.full(4, 37.5))
    np.testing.assert_array_equal(
        engine["plasma"], engine[population.draws["PVKG"]] * 80.0 / 1000
    )


def test_the_retention_of_the_toy_spans_the_risk(tmp_path: Path) -> None:
    """The retention of the patients over the scan spans the range of the risk."""
    population = _population()
    tree = scalar_tree(
        RISK.scalars[0].formula,
        knobs=[knob.id for knob in RISK.knobs],
        optional=RISK.compiled().optional,
        draws=RISK.population.names,
        scalars=[],
        times=RISK.simulation.times,
    )
    retention = []
    for resection in RISK.scan.values:
        curves = _engine_curves(
            population,
            RISK,
            tmp_path / "population.xml",
            population_scores(RISK),
            {},
            ["C"],
            resection=resection,
            times=RISK.simulation.times,
        )
        scope = ScalarScope(
            times=np.asarray(RISK.simulation.times),
            curves=curves,
            knobs={},
            known={},
            draws={},
            scalars={},
        )
        retention.append(scalar_values(tree, scope))
    values = np.concatenate(retention)
    assert values.shape == (48,)
    assert np.isfinite(values).all()
    assert 0.03 < values.min() < 0.1
    assert 0.85 < values.max() < 0.97
    # more resection, more retention
    assert (retention[0] < retention[1]).all() and (retention[1] < retention[2]).all()


#: the namespace of distrib, whose uncertainties a factory writes into a model
DISTRIB_NS = "http://www.sbml.org/sbml/level3/version1/distrib/version1"


def _with_distrib(sbml: str) -> str:
    """Get the SBML of the toy with an uncertainty of distrib of `COBW`."""
    declared = sbml.replace(
        'level="3" version="1">',
        f'level="3" version="1" xmlns:distrib="{DISTRIB_NS}" distrib:required="true">',
        1,
    )
    parameter = re.search(r'<parameter id="COBW"[^>]*/>', declared)
    assert parameter is not None
    uncertainty = (
        parameter.group(0).removesuffix("/>") + "><distrib:listOfUncertainties>"
        "<distrib:uncertainty><distrib:listOfUncertParameters>"
        '<distrib:uncertParameter distrib:type="standardDeviation" '
        'distrib:value="0.1"/></distrib:listOfUncertParameters>'
        "</distrib:uncertainty></distrib:listOfUncertainties></parameter>"
    )
    return declared.replace(parameter.group(0), uncertainty)


def test_the_web_app_runs_the_population_of_a_distrib_model_bitwise(
    tmp_path: Path,
) -> None:
    """The web app strips distrib without writing the numbers of the SBML again.

    libsbml writes a double with 15 significant digits, so a population SBML it
    wrote again would draw other patients than the service; the web app strips
    the uncertainties with the DOM, so its compiled model is the one of the
    text the service runs and its patients are the ones of the service.
    """
    from sbmlsim.engine import import_core
    from sbmlsim.webapp.compile import compile_sbml, prepare_sbml

    population = population_sbml(_with_distrib(_sbml()), RISK, "population")
    assert "distrib:uncertainty" in population.sbml
    prepared = prepare_sbml(population.sbml)
    assert "distrib" not in prepared
    # the compiled model of the web app is the one of the text of the service
    core = import_core()
    assert compile_sbml(population.sbml).wasm == core.compile_sbml(population.sbml).wasm
    selections = [*population.draws.values(), *RISK.population.targets, "C"]
    knobs = {"bw": 80.0, "age": 60.0, "liver_volume": 1700.0}
    served, page = (
        _engine_curves(
            replace(population, sbml=sbml),
            RISK,
            tmp_path / f"{name}.xml",
            population_scores(RISK),
            knobs,
            selections,
            times=RISK.simulation.times,
        )
        for name, sbml in (("served", population.sbml), ("page", prepared))
    )
    for selection in selections:
        np.testing.assert_array_equal(page[selection], served[selection], selection)


def test_the_scores_are_the_design_of_the_seed() -> None:
    """The scores are the random design of the seed, the same in every call."""
    scores = population_scores(RISK)
    assert scores.shape == (16, 5)
    np.testing.assert_array_equal(population_scores(RISK), scores)
    dimension = designs.random(
        {f"{SCORE_PREFIX}{k}": SamplingNormal(mean=0.0, sd=1.0) for k in range(5)},
        16,
        seed=36,
        id="population",
    )
    np.testing.assert_array_equal(
        scores,
        np.column_stack([dimension.values[f"{SCORE_PREFIX}{k}"] for k in range(5)]),
    )
    reseeded = RISK.model_copy(
        update={"population": RISK.population.model_copy(update={"seed": 2})}
    )
    assert not np.array_equal(population_scores(reseeded), scores)


def _with_targets(targets: Mapping[str, str]) -> PopulationPanel:
    """Get the panel of the toy with other targets of its population."""
    return PopulationPanel.model_validate(
        {
            **RISK.model_dump(),
            "population": {**RISK.population.model_dump(), "targets": targets},
        }
    )


def test_an_unknown_target_is_refused() -> None:
    """A target which is no parameter or compartment of the model is refused."""
    with pytest.raises(ValueError, match=r"'NOPE'.*no parameter and no compartment"):
        _population(_with_targets({"NOPE": "FUPTAKE"}))


def test_a_target_which_an_assignment_rule_sets_is_refused() -> None:
    """The variable of an assignment rule is the value of its rule, no target."""
    sbml = re.sub(
        r'<parameter id="kup" name="([^"]*)" value="[^"]*" units="per_min" '
        r'constant="true"',
        r'<parameter id="kup" name="\1" units="per_min" constant="false"',
        _sbml(),
    )
    rule = (
        '<assignmentRule variable="kup"><math xmlns="http://www.w3.org/1998/Math/'
        'MathML"><cn> 0.1 </cn></math></assignmentRule>'
    )
    sbml = sbml.replace("<listOfRules>", f"<listOfRules>{rule}")
    assert rule in sbml and 'constant="false"' in sbml
    with pytest.raises(ValueError, match=r"'kup'.*assignment rule"):
        population_sbml(sbml, _with_targets({"kup": "FUPTAKE"}), "population")


def test_the_variable_of_a_rate_rule_starts_at_its_target() -> None:
    """A target which a rate rule changes is the start of its integration."""
    population = _population(_with_targets({"C": "FUPTAKE"}))
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(population.sbml)
    assignment = doc.getModel().getInitialAssignmentBySymbol("C")
    assert libsbml.formulaToL3String(assignment.getMath()) == f"{DRAW_PREFIX}FUPTAKE"


def test_a_target_which_reads_itself_is_refused() -> None:
    """A target whose formula reads a model value assigned from it is a cycle."""
    with pytest.raises(ValueError, match=r"'plasma'.*\(plasma -> C -> plasma\)"):
        _population(_with_targets({"plasma": "C*0.04*BW/12.5"}))


@pytest.mark.parametrize(
    "sid",
    [
        f"{KNOB_PREFIX}bw",
        f"{DRAW_PREFIX}FUPTAKE",
        f"{SCORE_PREFIX}0",
        f"{KNOWN_PREFIX}liver_volume",
    ],
)
def test_an_id_of_the_model_is_never_renamed(sid: str) -> None:
    """An id of the population which the model has already is refused, not renamed."""
    sbml = (
        _sbml()
        .replace('id="kup"', f'id="{sid}"')
        .replace("<ci> kup </ci>", f"<ci> {sid} </ci>")
    )
    with pytest.raises(ValueError, match=f"'{sid}'"):
        population_sbml(sbml, RISK, "population")


def test_the_toy_project_declares_the_population() -> None:
    """The project of the toy has the population panel on its page."""
    assert PROJECT.populations_of("population") == {"risk": RISK}
    assert isinstance(PROJECT.app, App)
    assert PROJECT.app.pages[0].panels == ("risk",)
    assert PROJECT.variant_path("population") == MODEL_PATH


# the run of a population in the service


def _runner(project: Project = PROJECT, **kwargs: Any) -> tuple[PanelRunner, Any]:
    """Get a runner of the toy and the entry of its model."""
    registry = ModelRegistry.of_projects({"toy": project})
    return PanelRunner(registry, **kwargs), registry.entry("toy")


def _with_scalars(*scalars: PanelScalar) -> PopulationPanel:
    """Get the panel of the toy with more scalars."""
    return PopulationPanel.model_validate(
        {
            **RISK.model_dump(),
            "scalars": [
                *RISK.model_dump()["scalars"],
                *(s.model_dump() for s in scalars),
            ],
        }
    )


def test_a_run_answers_a_scalar_per_patient(tmp_path: Path) -> None:
    """Every scalar and draw is one value per patient, `cmax` in its declared unit."""
    runner, entry = _runner()
    # a value of the scan which is not the default of its knob, 0.5
    result = runner.population(entry, RISK, {}, 0.9)
    assert isinstance(result, PopulationResult)
    assert result.scan == 0.9
    assert result.variant == "population"
    assert result.failed == ()
    assert result.seconds > 0.0
    assert list(result.scalars) == ["R15", "pdr", "p", "cmax"]
    assert list(result.draws) == ["FUPTAKE", "PVKG", "LIVVOLKG", "LIVBFKG"]
    for values in (*result.scalars.values(), *result.draws.values()):
        assert values.shape == (16,)
        assert np.isfinite(values).all()
    population, _ = runner.population_model(entry, RISK, None)
    assert result.model_sha256 == population.sha256
    assert result.units["cmax"].text == "ng/ml"
    assert result.units["R15"].unit is None

    # a direct simulation of the population SBML at the state of the run
    curves = _engine_curves(
        population,
        RISK,
        tmp_path / "population.xml",
        population_scores(RISK),
        {},
        ["C", *population.draws.values()],
        resection=0.9,
        times=RISK.simulation.times,
    )
    cmax = curves["C"].max(axis=1)
    # the peak of the fixed dose varies by the patient
    assert np.unique(cmax).size == 16
    np.testing.assert_allclose(result.scalars["cmax"], 1000.0 * cmax, rtol=1e-14)
    for name, sid in population.draws.items():
        np.testing.assert_array_equal(result.draws[name], curves[sid][:, 0])
    scope = ScalarScope(
        times=np.asarray(RISK.simulation.times),
        curves={"C": curves["C"]},
        knobs={},
        known={},
        draws={},
        scalars={},
    )
    tree = scalar_tree(
        RISK.scalars[0].formula,
        knobs=[knob.id for knob in RISK.knobs],
        optional=["liver_volume"],
        draws=RISK.population.names,
        scalars=[],
        times=RISK.simulation.times,
    )
    np.testing.assert_array_equal(result.scalars["R15"], scalar_values(tree, scope))


def test_every_value_of_the_scan_runs_the_same_patients() -> None:
    """The value of the scan reaches the simulation, the patients are the same."""
    runner, entry = _runner()
    low = runner.population(entry, RISK, {}, 0.1)
    high = runner.population(entry, RISK, {}, 0.9)
    assert (low.scan, high.scan) == (0.1, 0.9)
    # more resection, more retention, and a peak which does not read it
    assert (low.scalars["R15"] < high.scalars["R15"]).all()
    assert (low.scalars["pdr"] > high.scalars["pdr"]).all()
    np.testing.assert_array_equal(low.scalars["cmax"], high.scalars["cmax"])
    # the same patients in every box, by their bits
    for name, values in low.draws.items():
        np.testing.assert_array_equal(high.draws[name], values)
        assert values.tobytes() == high.draws[name].tobytes()


def test_a_later_scalar_reads_an_earlier_one_before_its_factor() -> None:
    """A scalar reads an earlier one in its derived unit; the factor is the output's."""
    panel = _with_scalars(PanelScalar(id="twice", formula="2*cmax"))
    runner, entry = _runner()
    result = runner.population(entry, panel, {}, 0.5)
    cmax = (
        result.scalars["cmax"]
        / scalar_units(runner.population_model(entry, panel, None)[1], panel)["cmax"][1]
    )
    np.testing.assert_array_equal(result.scalars["twice"], 2.0 * cmax)
    assert result.units["twice"].text == "mg/l"
    units = scalar_units(runner.population_model(entry, panel, None)[1], panel)
    assert units["twice"][1] == 1.0
    assert units["cmax"][1] == pytest.approx(1000.0, rel=1e-12)
    assert units["R15"] == (UNITLESS, 1.0)
    assert units["pdr"][0].text == "1/min"


def test_the_population_is_fixed_by_its_seed() -> None:
    """The draws are the ones of the seed whatever the knobs they do not read."""
    runner, entry = _runner()
    light = runner.population(entry, RISK, {"bw": 60.0}, 0.5)
    heavy = runner.population(entry, RISK, {"bw": 100.0}, 0.5)
    for name in ("FUPTAKE", "PVKG", "LIVVOLKG", "LIVBFKG"):
        np.testing.assert_array_equal(light.draws[name], heavy.draws[name])
    # the fixed dose into the plasma of a heavier patient is a lower peak
    assert (heavy.scalars["cmax"] < light.scalars["cmax"]).all()
    np.testing.assert_allclose(
        heavy.scalars["cmax"] * 100.0, light.scalars["cmax"] * 60.0, rtol=1e-12
    )
    # the age looks up the other table of the liver
    older = runner.population(entry, RISK, {"age": 70.0}, 0.5)
    np.testing.assert_array_equal(older.draws["FUPTAKE"], light.draws["FUPTAKE"])
    assert not np.array_equal(older.draws["LIVBFKG"], light.draws["LIVBFKG"])
    # a known liver volume per kg reads the weight
    known = {"liver_volume": 1500.0}
    light = runner.population(entry, RISK, {**known, "bw": 60.0}, 0.5)
    heavy = runner.population(entry, RISK, {**known, "bw": 100.0}, 0.5)
    np.testing.assert_array_equal(light.draws["FUPTAKE"], heavy.draws["FUPTAKE"])
    assert not np.array_equal(light.draws["LIVVOLKG"], heavy.draws["LIVVOLKG"])
    # a run again is the run
    again = runner.population(entry, RISK, {**known, "bw": 100.0}, 0.5)
    for name, values in heavy.scalars.items():
        np.testing.assert_array_equal(again.scalars[name], values)


def test_an_unknown_optional_knob_reads_its_default() -> None:
    """An optional knob left out or `None` is unknown: flag 0, value its default."""
    panel = _with_scalars(
        PanelScalar(id="lv", formula="liver_volume"),
        PanelScalar(id="kn", formula="known_liver_volume"),
    )
    runner, entry = _runner()
    left_out = runner.population(entry, panel, {"bw": 80.0}, 0.9)
    unknown = runner.population(entry, panel, {"bw": 80.0, "liver_volume": None}, 0.9)
    for name in (*left_out.scalars, *left_out.draws):
        values = left_out.scalars.get(name, left_out.draws.get(name))
        other = unknown.scalars.get(name, unknown.draws.get(name))
        np.testing.assert_array_equal(values, other)
    np.testing.assert_array_equal(left_out.scalars["lv"], np.full(16, 1500.0))
    np.testing.assert_array_equal(left_out.scalars["kn"], np.zeros(16))
    reference = evaluate_population(
        panel.compiled(),
        {"bw": 80.0, "age": 50.0, "liver_volume": None},
        population_scores(panel),
    )
    np.testing.assert_array_equal(left_out.draws["LIVVOLKG"], reference["LIVVOLKG"])

    known = runner.population(entry, panel, {"bw": 80.0, "liver_volume": 1500.0}, 0.9)
    np.testing.assert_array_equal(known.scalars["kn"], np.ones(16))
    assert not np.array_equal(known.draws["LIVVOLKG"], left_out.draws["LIVVOLKG"])


def test_a_value_which_is_no_scan_value_is_refused() -> None:
    """A run is of a value of the scan, compared as a double."""
    runner, entry = _runner()
    with pytest.raises(
        KnobValueError, match=r"0\.3.*'resection'.*\[0\.1, 0\.5, 0\.9\]"
    ):
        runner.population(entry, RISK, {}, 0.3)
    with pytest.raises(KnobValueError, match=r"'resection'.*scan"):
        runner.population(entry, RISK, {"resection": 0.5}, 0.5)


@pytest.mark.parametrize(
    ("values", "error", "match"),
    [
        ({"bw": None}, KnobValueError, "'bw'.*not optional"),
        ({"bw": 10.0}, KnobValueError, "'bw'.*outside the bounds"),
        ({"height": 1.0}, UnknownKnob, "'height'"),
    ],
)
def test_the_values_of_a_run_are_checked(
    values: Mapping[str, float | None], error: type[Exception], match: str
) -> None:
    """A value a knob does not take and an id of no knob are refused before a run."""
    runner, entry = _runner()
    with pytest.raises(error, match=match):
        runner.population(entry, RISK, values, 0.5)


def test_failed_patients_are_null_and_listed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A patient which does not integrate is `NaN` and listed, never an exception."""
    scores = population_scores(RISK).copy()
    # an uptake of exp(0.25 * 4000) per minute, an infinite one, which the
    # integrator cannot take
    scores[3, 0] = 4e3

    def forced(panel: PopulationPanel) -> np.ndarray:
        return scores

    monkeypatch.setattr(population_module, "population_scores", forced)
    runner, entry = _runner()
    result = runner.population(entry, RISK, {}, 0.5)
    assert result.failed == (3,)
    others = np.arange(16) != 3
    for values in (*result.scalars.values(), *result.draws.values()):
        assert np.isnan(values[3])
        assert np.isfinite(values[others]).all()


def _with_knob(knob: Knob) -> PopulationPanel:
    """Get the panel of the toy with one more knob."""
    dumped = RISK.model_dump(mode="json")
    dumped["knobs"].append(knob.model_dump(mode="json"))
    return PopulationPanel.model_validate(dumped)


def _startup_project(panel: PopulationPanel) -> Project:
    """Get the toy project of another population panel `risk`.

    A copy without the validation of a project, which would validate the
    panel again, so a panel the declaration refuses reaches the service.
    """
    return PROJECT.model_copy(update={"populations": {"risk": panel}})


def _draw_named_kup() -> PopulationPanel:
    """Get the panel of the toy whose uptake draw is named as a model parameter."""
    dumped = RISK.model_dump()
    dumped["population"]["draws"][0]["name"] = "kup"
    dumped["population"]["targets"]["f_uptake"] = "kup"
    dumped["plots"] = [
        plot for plot in dumped["plots"] if plot.get("draw") != "FUPTAKE"
    ]
    return PopulationPanel.model_validate(dumped)


def _knob_named_fqh() -> PopulationPanel:
    """Get the panel of the toy with a knob named as a model parameter."""
    knob = Knob(id="FQh", label="fraction", min=0.0, max=1.0, default=0.5)
    dumped = RISK.model_dump(mode="json")
    dumped["knobs"].append(knob.model_dump())
    dumped["scalars"].append({"id": "q", "formula": "FQh*max(C)"})
    return PopulationPanel.model_validate(dumped)


def _with_change(formula: str) -> PopulationPanel:
    """Get the panel of the toy with a change of a formula of the dose at 5 min."""
    change = PanelChange(time=5.0, target="DOSE", formula=formula)
    return PopulationPanel.model_validate(
        {
            **RISK.model_dump(),
            "simulation": RISK.simulation.model_copy(update={"changes": (change,)}),
        }
    )


@pytest.mark.parametrize(
    ("panel", "match"),
    [
        (
            _with_targets({**RISK.population.targets, "DOSE": "NOPE"}),
            "'NOPE'.*no constant parameter",
        ),
        (
            _with_targets({**RISK.population.targets, "DOSE": "C*0.04*bw"}),
            "'C'.*no constant parameter and no constant compartment",
        ),
        (
            _with_scalars(PanelScalar(id="cnope", formula="max(NOPE)")),
            "'NOPE'.*no selection",
        ),
        (
            # a defensive check of a state the declaration refuses: a copy
            # without its validation, which the service reads again
            RISK.model_copy(
                update={"scalars": (PanelScalar(id="c7", formula="at(C, 7.5)"),)}
            ),
            r"7\.5.*no output time",
        ),
        (
            _with_scalars(PanelScalar(id="cvol", formula="max(C)", unit="ml")),
            "'cvol'.*does not convert",
        ),
        (
            _with_scalars(
                PanelScalar(id="lvr", formula="liver_volume*(1 - resection)", unit="mg")
            ),
            "'lvr'.*does not convert",
        ),
        (
            _with_knob(
                Knob(
                    id="extra",
                    label="extra",
                    target="NOPE_T",
                    min=0.0,
                    max=1.0,
                    default=0.5,
                )
            ),
            "it sets 'NOPE_T', the target of the knob 'extra'",
        ),
        (_draw_named_kup(), "'kup'.*id of the model"),
        (
            _with_scalars(PanelScalar(id="kup", formula="max(C)")),
            "'kup'.*id of the model",
        ),
        (_knob_named_fqh(), "'FQh'.*id of the model"),
        (
            _with_change("nonsense*2"),
            r"'nonsense\*2' of the change of 'DOSE' at 5\.0.*reads \['nonsense'\], "
            "which are no knobs of the panel and no entities of the model",
        ),
        (
            _with_change("plasma*plasma"),
            r"'plasma\*plasma' of the change of 'DOSE'.*no change a page runs",
        ),
    ],
    ids=[
        "unknown-symbol",
        "non-constant-symbol",
        "unknown-selection",
        "no-output-time",
        "unit",
        "knob-unit",
        "entity",
        "draw-id",
        "scalar-id",
        "knob-id",
        "change-symbol",
        "change-form",
    ],
)
def test_the_startup_refuses(panel: PopulationPanel, match: str) -> None:
    """A population the model cannot run is refused when the service starts."""
    with pytest.raises(
        ValueError,
        match=r"(?s)population panel 'risk' of the model 'toy' in its variant "
        rf"'population'.*{match}",
    ):
        ModelRegistry.of_projects({"toy": _startup_project(panel)})


def test_a_scalar_reads_a_knob_in_its_unit() -> None:
    """A knob is a number in the unit it declares, so a scalar of it has a unit."""
    panel = _with_scalars(
        PanelScalar(id="lvr", formula="liver_volume*(1 - resection)", unit="ml"),
        PanelScalar(id="lvkg", formula="liver_volume / bw"),
    )
    runner, entry = _runner(_startup_project(panel))
    units = scalar_units(runner.population_model(entry, panel)[1], panel)
    assert units["lvr"][0].text == "ml"
    assert units["lvr"][1] == 1.0
    assert units["lvkg"][0].text == "ml/kg"
    result = runner.population(entry, panel, {"liver_volume": 1800.0}, 0.9)
    np.testing.assert_array_equal(
        result.scalars["lvr"], np.full(16, 1800.0 * (1 - 0.9))
    )
    np.testing.assert_array_equal(result.scalars["lvkg"], np.full(16, 1800.0 / 75.0))


def test_a_target_reads_a_constant_compartment() -> None:
    """A constant compartment of the model is read by a target, as a parameter is."""
    panel = _with_targets({**RISK.population.targets, "DOSE": "plasma*15"})
    runner, entry = _runner(_startup_project(panel))
    result = runner.population(entry, panel, {}, 0.5)
    # the dose of 15 mg per litre of the drawn plasma, a peak of 15 mg/l
    np.testing.assert_allclose(result.scalars["cmax"], 15000.0, rtol=1e-12)


def test_a_flag_named_as_a_model_id_is_refused(tmp_path: Path) -> None:
    """The flag `known_<id>` of an optional knob takes no id of the model either."""
    sbml = (
        _sbml()
        .replace('id="kup"', 'id="known_liver_volume"')
        .replace("<ci> kup </ci>", "<ci> known_liver_volume </ci>")
    )
    path = tmp_path / "population.xml"
    path.write_text(sbml, encoding="utf-8")
    project = PROJECT.replace(variants={"population": path})
    with pytest.raises(ValueError, match="the flag 'known_liver_volume' takes an id"):
        ModelRegistry.of_projects({"toy": project})


def _variable_cobw(path: Path) -> Path:
    """Write a copy of the toy whose `COBW`, which a target reads, is not constant."""
    sbml = MODEL_PATH.read_text(encoding="utf-8")
    cobw = re.search(r'<parameter id="COBW"[^>]*/>', sbml)
    assert cobw is not None
    path.write_text(
        sbml.replace(
            cobw.group(0), cobw.group(0).replace('constant="true"', 'constant="false"')
        ),
        encoding="utf-8",
    )
    return path


def test_every_variant_a_request_may_name_is_checked(tmp_path: Path) -> None:
    """A population of a variant the app does not name is checked at startup.

    A request may name every variant of the project.
    """
    other = _variable_cobw(tmp_path / "other.xml")
    project = PROJECT.replace(variants={"population": MODEL_PATH, "other": other})
    app = project.load_app()
    assert app is not None and not app.variants
    with pytest.raises(
        ValueError,
        match=r"population panel 'risk' of the model 'toy' in its variant 'other'.*"
        r"'COBW', which is no constant parameter",
    ):
        ModelRegistry.of_projects({"toy": project})


def test_a_population_is_checked_on_the_variant_it_runs_on(tmp_path: Path) -> None:
    """A request without a variant runs on the variant the panel names."""
    from sbmlsim.panel_sbml import write_panels

    other = _variable_cobw(tmp_path / "other.xml")
    panel = RISK.model_copy(
        update={"simulation": RISK.simulation.model_copy(update={"variant": "other"})}
    )
    default = tmp_path / "population.xml"
    write_panels(MODEL_PATH, default, [PopulationPanel.model_validate(dict(panel))])
    project = PROJECT.replace(
        variants={"population": default, "other": other}, populations={}
    )
    assert "risk" in project.populations_of("population")
    assert project.populations_of("other") == {}
    with pytest.raises(
        ValueError,
        match=r"population panel 'risk' of the model 'toy' in its variant 'other'.*"
        r"'COBW', which is no constant parameter",
    ):
        ModelRegistry.of_projects({"toy": project})
    # a variant the panel names which the project does not have
    write_panels(
        MODEL_PATH,
        default,
        [
            PopulationPanel.model_validate(
                dict(
                    RISK.model_copy(
                        update={
                            "simulation": RISK.simulation.model_copy(
                                update={"variant": "nope"}
                            )
                        }
                    )
                )
            )
        ],
    )
    with pytest.raises(ValueError, match="runs on the variant 'nope', which is none"):
        ModelRegistry.of_projects(
            {"toy": project.replace(variants={"population": default})}
        )


def test_a_change_after_the_start_is_two_rows() -> None:
    """A scalar reads the state after a change at its time, `at` its last row."""
    change = PanelChange(time=5.0, target="C", value=20.0)
    panel = PopulationPanel.model_validate(
        {
            **_with_scalars(
                PanelScalar(id="at5", formula="at(C, 5)"),
                PanelScalar(id="at4", formula="at(C, 4)"),
            ).model_dump(),
            "simulation": RISK.simulation.model_copy(update={"changes": (change,)}),
        }
    )
    np.testing.assert_array_equal(scalar_times(panel)[22:26], [4.0, 5.0, 5.0, 6.0])
    runner, entry = _runner(_startup_project(panel))
    result = runner.population(entry, panel, {}, 0.5)
    assert result.failed == ()
    np.testing.assert_array_equal(result.scalars["at5"], np.full(16, 20.0))
    assert (result.scalars["at4"] < 20.0).all()
    # the peak is the state after the change
    np.testing.assert_allclose(result.scalars["cmax"], 20000.0, rtol=1e-12)


def test_the_registry_serves_the_population() -> None:
    """The registry answers a population panel by its id and refuses another one."""
    registry = ModelRegistry.of_projects({"toy": PROJECT})
    assert registry.population("toy", "risk") == RISK
    assert registry.population("toy", "risk", "population") == RISK
    assert "risk" in registry.entry("toy").parts()
    with pytest.raises(UnknownPanel, match="'nope'"):
        registry.population("toy", "nope")


def test_the_warm_model_is_keyed_by_its_sha256() -> None:
    """Two populations of one SBML share their warm model, another one has its own."""
    runner, entry = _runner()
    twin = RISK.model_copy(update={"id": "twin"})
    population, model = runner.population_model(entry, RISK, None)
    twin_population, twin_model = runner.population_model(entry, twin, None)
    assert twin_population.sha256 == population.sha256
    assert twin_model is model
    dumped = RISK.model_dump()
    dumped["population"]["draws"][0]["s"] = 0.6
    other = PopulationPanel.model_validate(dumped)
    other_population, other_model = runner.population_model(entry, other, None)
    assert other_population.sha256 != population.sha256
    assert other_model is not model


def test_a_run_holds_a_slot_of_its_model() -> None:
    """A run of a population is admitted as the run of a panel."""
    runner, entry = _runner(max_waiting=1)
    entered, release = threading.Event(), threading.Event()

    def hold() -> None:
        with runner.admitted("toy"):
            entered.set()
            release.wait(10)

    thread = threading.Thread(target=hold)
    thread.start()
    try:
        assert entered.wait(10)
        with pytest.raises(ModelBusy):
            runner.population(entry, RISK, {}, 0.5)
    finally:
        release.set()
        thread.join()
