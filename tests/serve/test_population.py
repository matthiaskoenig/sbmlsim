"""The population SBML of a population panel and the scores of its patients."""

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import libsbml
import numpy as np
import pytest

from examples.panels.population import PROJECT, RISK
from examples.panels.population_model import MODEL_PATH
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.panel import DRAW_PREFIX, App, Knob, PopulationPanel
from sbmlsim.population import Measured
from sbmlsim.population.compiler import evaluate_population
from sbmlsim.population.symbols import KNOWN_SYMBOL
from sbmlsim.serve.augment import KNOB_PREFIX
from sbmlsim.serve.population import (
    KNOWN_PREFIX,
    SCORE_PREFIX,
    PopulationModel,
    population_sbml,
    population_scores,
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

    assert population.scores == tuple(f"{SCORE_PREFIX}{k}" for k in range(4))
    # the knobs a formula reads, in the order of the knobs; the resection is
    # read by no formula, it sets its target alone
    assert dict(population.knobs) == {
        knob: f"{KNOB_PREFIX}{knob}" for knob in ("bw", "age", "liver_volume")
    }
    assert dict(population.known) == {
        KNOWN_SYMBOL.format("liver_volume"): f"{KNOWN_PREFIX}liver_volume"
    }
    assert dict(population.draws) == {
        name: f"{DRAW_PREFIX}{name}" for name in ("FUPTAKE", "LIVVOLKG", "LIVBFKG")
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
        assert model.getParameter(sid) is not None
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
    # FUPTAKE reads `exp`, an elementary function of the engine and of numpy
    fuptake = engine[population.draws["FUPTAKE"]]
    assert (_ulps(fuptake, reference["FUPTAKE"]) <= FUNCTION_ULPS).all()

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
        ["kup", "DOSE"],
    )
    formula = compile_formula("uptake*bw/75")
    expected = formula.evaluate_array(
        [np.asarray(knobs[s], dtype=np.float64) for s in formula.symbols], 4
    )
    np.testing.assert_array_equal(engine["kup"], expected)
    np.testing.assert_array_equal(engine["DOSE"], np.full(4, 0.5 * 80.0))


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


def test_the_scores_are_the_design_of_the_seed() -> None:
    """The scores are the random design of the seed, the same in every call."""
    scores = population_scores(RISK)
    assert scores.shape == (16, 4)
    np.testing.assert_array_equal(population_scores(RISK), scores)
    dimension = designs.random(
        {f"{SCORE_PREFIX}{k}": SamplingNormal(mean=0.0, sd=1.0) for k in range(4)},
        16,
        seed=1,
        id="population",
    )
    np.testing.assert_array_equal(
        scores,
        np.column_stack([dimension.values[f"{SCORE_PREFIX}{k}"] for k in range(4)]),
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
