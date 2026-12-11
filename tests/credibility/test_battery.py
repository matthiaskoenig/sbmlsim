"""The generic battery of the checks of the variants of a model (`sbmlsim.credibility.battery`).

The checks run on small antimony models and on the toy credibility package,
whose battery hook (`tests.credibility_toy.battery`) doses A; the rebuild runs
on the factory of the toy project of `tests.project_toy`.
"""

import dataclasses
import json
import math
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar, override

import antimony
import libsbml
import pytest

from sbmlsim.credibility import (
    BATTERY_CHECKS,
    Battery,
    BatteryHook,
    BatteryResult,
    BatteryRun,
    BatteryStatus,
    Check,
    CredibilityAssessment,
    FactorStatus,
    Verdict,
    assess_table,
    run_battery,
    write_outputs,
)
from sbmlsim.credibility.battery import (
    BatteryCase,
    BatteryCollector,
    BatteryContribution,
    BatterySettings,
    accumulating_states,
    battery_settings_of,
    read_build,
)
from sbmlsim.credibility.factors import TESTSUITE_CASES, TESTSUITE_PASSED
from sbmlsim.credibility.report import battery_table
from sbmlsim.credibility.verification import (
    NON_NEGATIVITY,
    PLAUSIBILITY,
    REBUILD,
    STEADY_STATE,
)
from sbmlsim.project import CheckSettings, CredibilitySettings, Project
from sbmlsim.project_checks import check_battery
from sbmlsim.simulation import Change, Simulation
from sbmlsim.simulation.definition import child_seed
from sbmlsim.simulator import Simulator
from tests.credibility.tables import PROVENANCE, battery_of, fit_table, verification_of
from tests.credibility_toy import PROJECT
from tests.credibility_toy.battery import BATTERY, DECAY
from tests.credibility_toy.credibility import CREDIBILITY
from tests.project_toy import PROJECT as TOY_PROJECT

DATA = Path(__file__).parents[1] / "data" / "credibility"

#: a source of A at its steady state which flows into the sink B
STEADY = """
model steady
  compartment V = 1;
  species A in V = 2; species B in V = 0;
  k0 = 1; k = 0.5;
  SOURCE: => A; k0;
  FLOW: A => B; k * A;
  {extra}
end
"""


def _sbml(path: Path, text: str) -> Path:
    """Write the SBML of an antimony model."""
    antimony.clearPreviousLoads()
    if antimony.loadAntimonyString(text) < 0:
        raise ValueError(antimony.getLastError())
    path.write_text(
        antimony.getSBMLString(antimony.getMainModuleName()), encoding="utf-8"
    )
    return path


#: the settings of the battery of the steady model: it starts at its steady state
STEADY_SETTINGS = {"steady_state": True}


def _project(tmp_path: Path, extra: str = "", model: str = STEADY) -> Project:
    """Get a project of a model without a hook, fits and factory."""
    path = _sbml(tmp_path / "model.xml", model.replace("{extra}", extra))
    return Project(
        name="steady",
        root=tmp_path,
        variants={"default": path},
        credibility_settings=CredibilitySettings(battery_settings=STEADY_SETTINGS),
    )


def _battery(project: Project, **kwargs: object) -> Battery:
    return run_battery(
        project,
        rebuild=False,
        **kwargs,  # ty: ignore[invalid-argument-type]
    )


def test_a_sound_model_passes(tmp_path: Path) -> None:
    battery = _battery(_project(tmp_path))
    assert [r.check for r in battery.results] == list(BATTERY_CHECKS)
    statuses = {r.check.id: r.status for r in battery.results}
    assert statuses == {
        "non_negativity": BatteryStatus.PASSED,
        "steady_state": BatteryStatus.PASSED,
        "plausibility": BatteryStatus.PASSED,
        "rebuild": BatteryStatus.NOT_APPLICABLE,
    }
    # the sink B accumulates, A stays at its start
    assert battery.result(STEADY_STATE).cases == 1
    assert battery.result(NON_NEGATIVITY).cases == 2
    assert battery.sections == {}
    assert battery.settings.startswith("sbmlsim-core CVODE BDF, rtol 1e-10")
    assert "steady state" in battery.settings
    assert "Second simulators" not in battery.settings


def test_the_accumulating_states(tmp_path: Path) -> None:
    path = _sbml(tmp_path / "steady.xml", STEADY.replace("{extra}", ""))
    doc = libsbml.readSBMLFromFile(str(path))
    assert accumulating_states(doc.getModel()) == ("B",)
    build = read_build("default", path)
    assert (build.species, build.states) == (("A", "B"), ())
    assert build.accumulating == frozenset({"B"})


def test_a_state_which_moves_fails_the_steady_state(tmp_path: Path) -> None:
    result = _battery(_project(tmp_path, "A = 3;")).result(STEADY_STATE)
    assert result.status is BatteryStatus.FAILED
    assert result.problems[0].startswith("default: 'A' changes by ")
    assert result.at == "default: A"


def test_a_negative_species_fails_the_non_negativity(tmp_path: Path) -> None:
    project = _project(tmp_path, "species C in V = 1; DRAIN: C => ; 0.1;")
    result = _battery(project).result(NON_NEGATIVITY)
    assert result.status is BatteryStatus.FAILED
    assert result.problems[0].startswith("default without a change: 'C' reaches ")


def test_a_compartment_without_a_volume_is_implausible(tmp_path: Path) -> None:
    result = _battery(_project(tmp_path, "compartment Vx = 0;")).result(PLAUSIBILITY)
    assert result.status is BatteryStatus.FAILED
    assert result.problems == ("default: the compartment 'Vx' has the size 0",)


def test_a_fitted_value_at_its_bound_is_implausible(
    credibility_project: Project, tmp_path: Path
) -> None:
    (fit_id,) = credibility_project.adopted_fits().values()
    fits = tmp_path / "fits"
    record = credibility_project.adopted_record(fit_id)
    shutil.copytree(record, fits / fit_id)
    parameters = fits / fit_id / "parameters.json"
    data = json.loads(parameters.read_text(encoding="utf-8"))
    project = credibility_project.replace(fits_dir=fits)
    pid, parameter = next(iter(project.fit_records().parameters.items()))
    assert parameter.upper_bound == 1.0
    _set_value(data, pid, parameter.upper_bound)
    parameters.write_text(json.dumps(data), encoding="utf-8")
    result = _battery(project).result(PLAUSIBILITY)
    assert result.status is BatteryStatus.FAILED
    assert result.problems == (
        f"the value 1 of '{pid}' of the fit '{fit_id}' lies at its upper bound 1",
    )


def _set_value(data: dict, pid: str, value: float) -> None:
    """Set the fitted value of a parameter in the JSON of the parameters of a fit."""
    for parameter_set in data["sets"]:
        parameter_set["values"][pid] = value


def test_the_hook_of_the_toy_package(credibility_project: Project) -> None:
    battery = run_battery(credibility_project)
    assert [r.check.id for r in battery.results] == list(BATTERY.order)
    assert all(r.passed is not False for r in battery.results), battery.results
    decay = battery.result(DECAY)
    assert (decay.status, decay.cases) == (BatteryStatus.PASSED, 2)
    assert [d["case"] for d in battery.sections["doses"]] == ["dose", "late dose"]
    # the hook simulates A from 0, at its steady state
    assert battery.result(STEADY_STATE).status is BatteryStatus.PASSED
    assert battery.settings.endswith("A dose of 1 of A at 0 and of 0.5 at 30.")
    assert "from 0 to 60 on a grid of 60 intervals" in battery.settings
    assert "cross_simulator" not in [r.check.id for r in battery.results]
    # the toy package has no factory
    assert battery.result(REBUILD).status is BatteryStatus.NOT_APPLICABLE


def test_the_steady_state_is_checked_when_declared(
    credibility_project: Project,
) -> None:
    """A decay does not start at its steady state, the check is not applicable without."""
    metadata = credibility_project.credibility_settings.metadata_type
    project = credibility_project.replace(
        credibility_settings=CredibilitySettings(metadata_type=metadata)
    )
    assert project.battery_hook() is None
    battery = _battery(project)
    assert [r.check for r in battery.results] == list(BATTERY_CHECKS)
    result = battery.result(STEADY_STATE)
    assert result.status is BatteryStatus.NOT_APPLICABLE
    assert "not declared to start at its steady state" in result.statement
    assert all(r.passed is not False for r in battery.results)
    declared = credibility_project.replace(
        credibility_settings=CredibilitySettings(
            metadata_type=metadata, battery_settings={"steady_state": True}
        )
    )
    assert _battery(declared).result(STEADY_STATE).status is BatteryStatus.FAILED


#: an oscillator, which never is at a steady state
OSCILLATOR = """
model oscillator
  compartment V = 1;
  species X in V = 1; species Y in V = 0;
  X' = Y; Y' = -X;
  {extra}
end
"""


def test_an_oscillator_is_verified(tmp_path: Path) -> None:
    project = _project(tmp_path, model=OSCILLATOR).replace(
        credibility_settings=CredibilitySettings()
    )
    battery = _battery(project)
    assert battery.result(STEADY_STATE).status is BatteryStatus.NOT_APPLICABLE
    # X and Y are negative half of the time
    assert battery.result(NON_NEGATIVITY).status is BatteryStatus.FAILED


def test_the_settings_of_the_project(tmp_path: Path) -> None:
    """The settings of the project lie over the ones of the hook."""
    project = _project(tmp_path).replace(
        credibility_settings=CredibilitySettings(
            battery_settings={"horizon": 10.0, "steps": 5, "steady_state": True}
        )
    )
    battery = _battery(project)
    assert "from 0 to 10 on a grid of 5 intervals" in battery.settings
    with_hook = battery_settings_of(
        PROJECT.replace(
            credibility_settings=CredibilitySettings(battery_settings={"horizon": 30.0})
        ),
        BATTERY,
    )
    assert (with_hook.horizon, with_hook.steps, with_hook.steady_state) == (
        30.0,
        60,
        True,
    )
    unknown = _project(tmp_path).replace(
        credibility_settings=CredibilitySettings(battery_settings={"horizn": 10.0})
    )
    with pytest.raises(ValueError, match=r"\['horizn'\], which are no settings"):
        _battery(unknown)


def test_the_settings_of_the_retired_check_are_refused(tmp_path: Path) -> None:
    """The settings, the field and the option of `cross_simulator` are no names any more."""
    for settings in (
        {"cross_simulator": False},
        {"engines": ["copasi"]},
        {"compile_timeout": 10.0},
    ):
        retired = _project(tmp_path).replace(
            credibility_settings=CredibilitySettings(
                battery_settings={**STEADY_SETTINGS, **settings}
            )
        )
        with pytest.raises(ValueError, match="no settings of the battery"):
            _battery(retired)
    with pytest.raises(TypeError, match="cross_simulator"):
        run_battery(_project(tmp_path), rebuild=False, cross_simulator=True)  # ty: ignore[unknown-argument]


class _RetiredOrder(BatteryHook):
    """A hook whose order names the check `cross_simulator`, retired in 0.61."""

    name: ClassVar[str] = "retired"
    order: ClassVar[tuple[str, ...]] = (
        "non_negativity",
        "steady_state",
        "cross_simulator",
        "plausibility",
        "rebuild",
    )


def test_an_order_which_names_the_retired_check_is_refused(tmp_path: Path) -> None:
    """An order is every check of the battery once, a retired one is none."""
    with pytest.raises(
        ValueError, match=r"is not its checks.*`cross_simulator` left the battery"
    ):
        _battery(_project(tmp_path), hook=_RetiredOrder())


#: a delayed event at 5 after the start, queued at the start of every simulation
DELAYED = """
model delayed
  compartment V = 1;
  species A in V = 2; species B in V = 0;
  E: at 5 after (time >= 0), t0=false: B = 5;
end
"""


def test_the_cases_do_not_depend_on_their_order(tmp_path: Path) -> None:
    """The events at the time 0 queue at 0, whichever case ran before."""
    path = _sbml(tmp_path / "delayed.xml", DELAYED)
    cases = (
        BatteryCase(name="late", changes={30.0: {"A": 1.0}}),
        BatteryCase(name="again", changes={}),
    )
    build = dataclasses.replace(read_build("default", path), cases=cases)
    run = BatteryRun(build, BatterySettings(horizon=60.0, steps=60))
    b = run.index["B"]
    assert list(run.zero[4:7, b]) == [0.0, 5.0, 5.0]
    assert list(run.cases["again"][:, b]) == list(run.zero[:, b])
    assert list(run.cases["late"][4:7, b]) == [0.0, 5.0, 5.0]


def test_a_change_off_the_grid_is_refused(tmp_path: Path) -> None:
    run = BatteryRun(
        read_build("default", _sbml(tmp_path / "m.xml", STEADY.replace("{extra}", ""))),
        BatterySettings(horizon=10.0, steps=10),
    )
    for at in (2.5, 10.0, -1.0):
        with pytest.raises(ValueError, match="no time of the grid"):
            run.run(BatteryCase(name="off", changes={at: {"A": 1.0}}))
    assert run.run(BatteryCase(name="on", changes={3.0: {"A": 1.0}})).shape[0] == 11


class _WrongHook(BatteryHook):
    """A hook which gives the result of a check it does not add."""

    name: ClassVar[str] = "wrong"
    checks: ClassVar[tuple[Check, ...]] = (DECAY,)

    @override
    def contribute(self, runs: Sequence[BatteryRun]) -> BatteryContribution:
        return BatteryContribution(
            results=(BatteryCollector().result(STEADY_STATE, "wrong"),)
        )


class _LeavesOut(BatteryHook):
    """A hook which leaves the variants of its map out of the steady state."""

    name: ClassVar[str] = "leaves"

    def __init__(self, reasons: dict[str, str]) -> None:
        self.reasons = reasons

    @override
    def read(self, variant: str, path: Path) -> object:
        return variant

    @override
    def not_applicable(self, check: str, data: object) -> str | None:
        return self.reasons.get(str(data)) if check == "steady_state" else None


def _two_variants(tmp_path: Path) -> Project:
    project = _project(tmp_path)
    other = _sbml(tmp_path / "other.xml", STEADY.replace("{extra}", ""))
    return project.replace(variants={**project.variants, "other": other})


def test_a_variant_is_left_out_of_a_check(tmp_path: Path) -> None:
    project = _two_variants(tmp_path)
    plain = _battery(project).result(STEADY_STATE)
    hook = _LeavesOut({"other": "It is a bodyweight model."})
    result = _battery(project, hook=hook).result(STEADY_STATE)
    assert result.status is BatteryStatus.PASSED
    assert result.cases < plain.cases
    assert "Left out: other: It is a bodyweight model." in result.statement
    assert _battery(project, hook=hook).result(NON_NEGATIVITY).cases == (
        _battery(project).result(NON_NEGATIVITY).cases
    )


def test_every_variant_left_out_is_not_applicable(tmp_path: Path) -> None:
    project = _two_variants(tmp_path)
    hook = _LeavesOut({"default": "No physiology.", "other": "A bodyweight model."})
    result = _battery(project, hook=hook).result(STEADY_STATE)
    assert result.status is BatteryStatus.NOT_APPLICABLE
    assert "default: No physiology." in result.statement
    assert "other: A bodyweight model." in result.statement


def test_a_hook_gives_the_results_of_its_checks(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="gives the results of"):
        _battery(_project(tmp_path), hook=_WrongHook())


def test_the_rebuild(tmp_path: Path) -> None:
    passed = run_battery(TOY_PROJECT).result(REBUILD)
    assert passed.status is BatteryStatus.PASSED
    assert passed.cases == len(TOY_PROJECT.compared_outputs(tmp_path / "none"))
    root = tmp_path / "root"
    models = root / "models"
    models.mkdir(parents=True)
    for path in TOY_PROJECT.variants.values():
        text = path.read_text(encoding="utf-8")
        if path.name == "toy.xml":
            text = text.replace('name="toy decay model"', 'name="the toy decay model"')
        (models / path.name).write_text(text, encoding="utf-8")
    changed = TOY_PROJECT.replace(
        root=root,
        variants={
            name: models / path.name for name, path in TOY_PROJECT.variants.items()
        },
        factory_dir=models,
    )
    failed = run_battery(changed).result(REBUILD)
    assert failed.status is BatteryStatus.FAILED
    assert failed.problems == ("'models/toy.xml' differs from its rebuild",)


def _broken_factory(directory: Path) -> None:
    raise RuntimeError("broken")


def test_a_factory_which_fails(tmp_path: Path) -> None:
    project = _project(tmp_path).replace(factory=_broken_factory, factory_dir=tmp_path)
    result = run_battery(project).result(REBUILD)
    assert result.status is BatteryStatus.FAILED
    assert result.problems == ("the factory failed: RuntimeError: broken",)


def test_the_settings_of_the_battery() -> None:
    with pytest.raises(ValueError, match="horizon of the battery is positive"):
        BatterySettings(horizon=0.0)
    with pytest.raises(ValueError, match="needs a step"):
        BatterySettings(steps=0)


def test_the_battery_round_trip(tmp_path: Path) -> None:
    battery = run_battery(PROJECT.replace(root=tmp_path))
    read = Battery.from_dict(json.loads(json.dumps(battery.to_dict())))
    assert read.to_dict() == battery.to_dict()
    assert read.sections == battery.sections
    assert math.isnan(read.result(REBUILD).largest)
    assert read.result("decay").check == DECAY


def test_the_battery_of_pkpdsim_0_19_is_refused() -> None:
    """A battery without the labels and factors of its checks, of pkpdsim 0.19."""
    data = json.loads((DATA / "assessment-0.19.json").read_text(encoding="utf-8"))
    with pytest.raises(KeyError, match="factor"):
        Battery.from_dict(data["verification"]["battery"])


def test_the_factor_cites_the_result_of_the_test_suite() -> None:
    """The numbers of the statement are the ones of the baseline of the test suite."""
    baseline = json.loads(
        (Path(__file__).parents[1] / "data" / "testsuite_baseline.json").read_text(
            encoding="utf-8"
        )
    )
    assert baseline["engine"] == "core"
    assert (
        baseline["n_passed"],
        baseline["n_cases"],
    ) == (TESTSUITE_PASSED, TESTSUITE_CASES)


def _with_battery(battery: Battery) -> CredibilityAssessment:
    fits = fit_table()
    verification = verification_of(fits, battery=battery)
    return assess_table(CREDIBILITY, fits, PROVENANCE, verification)


def _failed(battery: Battery, check: Check) -> Battery:
    return dataclasses.replace(
        battery,
        results=tuple(
            dataclasses.replace(r, status=BatteryStatus.FAILED, problems=("broken",))
            if r.check == check
            else r
            for r in battery.results
        ),
    )


def test_the_battery_in_an_assessment(tmp_path: Path) -> None:
    battery = battery_of()
    assessment = _with_battery(battery)
    applicable = [r.check.id for r in battery.results if r.passed is not None]
    for context in assessment.contexts:
        checks = [r["check"] for r in context.verification]
        assert checks[3:] == applicable
        factors = {f["id"]: f for f in context.factors}
        code = factors["numerical_code_verification"]
        assert code["status"] == FactorStatus.ASSESSED.value
        assert code["statement"].startswith(
            "sbmlsim simulates with its engine sbmlsim-core, which passes 1754 of "
            "the 1789 timecourse cases of the SBML Test Suite"
        )
        assert "agreement report of sbmlsim-compare" in code["statement"]
        assert "Non-negativity of 4 cases" in code["statement"]
        assert factors["software_quality_assurance"]["status"] == "assessed"
    assert assessment.context("dose").verdict is Verdict.SUPPORTED
    broken = _with_battery(_failed(battery, STEADY_STATE))
    for context in broken.contexts:
        if context.n_decisive:
            assert context.verdict is Verdict.NOT_VERIFIED, context.id
    record = tmp_path / "credibility.json"
    broken.to_json(record)
    read = CredibilityAssessment.from_json(record).verification
    assert read is not None
    assert broken.verification is not None
    assert read.to_dict() == broken.verification.to_dict()


def test_the_outputs_of_the_battery(tmp_path: Path) -> None:
    assessment = _with_battery(battery_of())
    table = battery_table(assessment)
    assert list(table["check"]) == [c.id for c in BATTERY_CHECKS]
    assert set(table["status"]) == {"passed", "not_applicable"}
    output = write_outputs(assessment, tmp_path / "credibility", hook=BATTERY)
    assert (
        (output / "battery.tsv")
        .read_text(encoding="utf-8")
        .startswith("check\tfactor\tstatus")
    )
    assert (output / "doses.tsv").read_text(encoding="utf-8").splitlines() == [
        "variant\tcase\tend",
        "default\tdose\t0.1",
    ]
    html = (output / "index.html").read_text(encoding="utf-8")
    assert "Battery of the variants" in html
    assert '<table class="decay-doses">' in html
    assert "battery of the variants</a>, 3 checks" in html
    # without the hook the battery shows its checks alone
    plain = write_outputs(assessment, tmp_path / "plain")
    assert not (plain / "doses.tsv").exists()
    assert "decay-doses" not in (plain / "index.html").read_text(encoding="utf-8")


def test_a_report_without_a_battery_run_has_the_tables_of_the_hook(
    tmp_path: Path,
) -> None:
    assessment = _with_battery(battery_of())
    assert assessment.verification is not None
    bare = dataclasses.replace(assessment.verification, battery=None)
    assessment = dataclasses.replace(assessment, verification=bare)
    output = write_outputs(assessment, tmp_path / "credibility", hook=BATTERY)
    assert (output / "doses.tsv").read_text(encoding="utf-8").splitlines() == [
        "variant\tcase\tend"
    ]


def test_the_known_failures_of_the_battery(credibility_project: Project) -> None:
    def run(project: Project) -> Battery:
        return _failed(battery_of(), STEADY_STATE)

    with pytest.raises(AssertionError, match="the check 'steady_state' failed"):
        check_battery(credibility_project, run)
    known = credibility_project.replace(
        checks=CheckSettings(battery={"steady_state": "the decay"})
    )
    check_battery(known, run)


def test_a_known_failure_is_shown_in_the_verification(
    credibility_project: Project, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sbmlsim.credibility.battery as module
    from sbmlsim.credibility import evaluate_fits, verify

    monkeypatch.setattr(
        module,
        "run_battery",
        lambda project, **kwargs: _failed(battery_of(), STEADY_STATE),
    )
    known = credibility_project.replace(
        checks=CheckSettings(battery={"steady_state": "the decay"})
    )
    verification = verify(known, evaluate_fits(known))
    assert verification.summary.battery is not None
    result: BatteryResult = verification.summary.battery.result(STEADY_STATE)
    assert result.passed is False
    assert result.problems == ("broken", "known failure: the decay")


# --- the draws of distrib ---

#: the steady model whose rate `k` is drawn
DRAWN = STEADY.replace("k = 0.5;", "k = normal(0.5, 0.05);")


class _Dosed(BatteryHook):
    """A hook of two cases of a dose of `A`."""

    name: ClassVar[str] = "dosed"

    @override
    def cases(self, data: object) -> Sequence[BatteryCase]:
        return [
            BatteryCase(
                name=f"dose {n}", changes={0.0: {"A": float(n)}}, added=frozenset({"A"})
            )
            for n in (1, 2)
        ]


def _drawn(path: Path, seed: int, case: float = 0.0) -> float:
    """Get `A` at the horizon of a simulation of the seed of the drawn model."""
    result = Simulator(relative_tolerance=1e-10, absolute_tolerance=1e-12).simulate(
        path,
        Simulation(
            end=100.0,
            times=[0.0, 100.0],
            changes=[Change(0.0, {"A": f"A + {case!r}"})] if case else [],
            seed=seed,
        ),
    )
    return float(result.values[-1, result.columns.index("A")])


def test_the_battery_draws_from_its_seed(tmp_path: Path) -> None:
    """The simulation `i` of a variant draws from `child_seed(seed, i)`, 0 without a change."""
    path = _sbml(tmp_path / "model.xml", DRAWN.replace("{extra}", ""))
    settings = BatterySettings(horizon=100.0, steps=1, seed=7)
    run = BatteryRun(read_build("default", path, _Dosed()), settings)

    k = Simulator().simulate(path, Simulation(end=1.0, steps=1, seed=7))
    assert run.values["k"] == float(k.values[0, k.columns.index("k")])
    assert run.values["k0"] == 1.0
    column = run.index["A"]
    assert run.zero[-1, column] == pytest.approx(_drawn(path, 7), rel=1e-6)
    for i, case in enumerate(("dose 1", "dose 2"), start=1):
        assert run.cases[case][-1, column] == pytest.approx(
            _drawn(path, child_seed(7, i), float(i)), rel=1e-6
        )
    # the cases draw other rates than the simulation without a change
    assert run.cases["dose 1"][-1, column] != pytest.approx(_drawn(path, 7, 1.0))


def test_a_battery_of_a_model_with_draws_runs_with_the_seed_of_the_project(
    tmp_path: Path,
) -> None:
    """The seed is a setting of the battery of the project, which its statement names."""
    project = _project(tmp_path, model=DRAWN).replace(
        credibility_settings=CredibilitySettings(battery_settings={"seed": 7})
    )
    battery = _battery(project)
    statuses = {r.check.id: r.status for r in battery.results}
    assert statuses["non_negativity"] is BatteryStatus.PASSED
    assert statuses["plausibility"] is BatteryStatus.PASSED
    assert "the draws of distrib from the seed 7" in battery.settings


def test_a_battery_of_a_model_with_draws_without_a_seed_is_refused(
    tmp_path: Path,
) -> None:
    """The refusal names the variant, the draws and the setting `seed`."""
    project = _project(tmp_path, model=DRAWN).replace(
        credibility_settings=CredibilitySettings(battery_settings={})
    )
    with pytest.raises(ValueError, match=r"'default'.*k__0.*battery_settings"):
        _battery(project)


def test_the_seed_of_the_battery_is_an_integer_of_64_bits() -> None:
    with pytest.raises(ValueError, match=r"\[0, 2\^64\)"):
        BatterySettings(seed=2**64)
    assert BatterySettings(seed=2**64 - 1).seed == 2**64 - 1
