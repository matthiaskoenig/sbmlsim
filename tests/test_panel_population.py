"""The declaration of a population panel and its contract `populationpanel/1`."""

import json
import pickle
import re
from typing import Any

import numpy as np
import pytest
from pydantic import ValidationError

from examples.panels.population import LIVER_TABLES, RISK
from sbmlsim.panel import (
    DEFAULT_BINS,
    DRAW_PREFIX,
    MAX_BINS,
    MAX_DRAWS,
    MAX_POPULATION_COORDINATES,
    MAX_SCALARS,
    MAX_SCAN_VALUES,
    MAX_SEED,
    POPULATION_CONTRACT,
    POPULATION_RESULT_CONTRACT,
    Choice,
    ContractError,
    DrawHistogram,
    ExperimentFigure,
    Knob,
    MapGeometry,
    MapPanel,
    MapReadout,
    Panel,
    PanelCurve,
    PanelDosing,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PanelSteadyState,
    PanelUncertainty,
    PopulationPanel,
    ScalarBoxPlot,
    population_from_payload,
    population_payload,
)
from sbmlsim.population import (
    LogNormal,
    Lookup,
    Measured,
    MultivariateNormal,
    MvnTable,
    Normal,
)
from tests.panel_payloads import RECORD, dumps, payloads

#: the units of the knobs of the ICG declaration, named: the units corpus of
#: the scan fixtures collects every literal `unit=` of the tests and is a
#: frozen record (`tests/simulator/test_scan_fixtures.py`)
PERCENT = "%"
YEAR = "yr"


def _with(panel: PopulationPanel = RISK, **changes: Any) -> PopulationPanel:
    """Get the panel of other fields, validated anew."""
    return PopulationPanel.model_validate({**dict(panel), **changes})


def _population(**changes: Any) -> PanelPopulation:
    """Get the population of `RISK` of other fields, validated anew."""
    return PanelPopulation.model_validate({**dict(RISK.population), **changes})


def _scan(*values: float, knob: str = "resection") -> PanelScanAxis:
    return PanelScanAxis(knob=knob, values=values)


def test_the_constants() -> None:
    assert POPULATION_CONTRACT == "populationpanel/1"
    assert POPULATION_RESULT_CONTRACT == "populationresult/1"
    assert (MAX_SCALARS, MAX_BINS) == (8, 100)
    assert DRAW_PREFIX == "panel_draw__"
    assert (MAX_POPULATION_COORDINATES, DEFAULT_BINS) == (3, 20)


def test_the_payload_round_trips() -> None:
    payload = population_payload(RISK)

    assert payload["contract"] == "populationpanel/1"
    assert population_from_payload(payload) == RISK
    # as a renderer reads it, through JSON
    assert population_from_payload(json.loads(json.dumps(payload))) == RISK
    assert set(payload) == {
        "contract",
        "panel",
        "axes",
        "simulation",
        "population",
        "scan",
        "scalars",
        "plots",
        "limits",
    }
    assert payload["panel"] == {
        "id": "risk",
        "title": RISK.title,
        "subtitle": RISK.subtitle,
    }
    assert set(payload["population"]) == {"n", "seed", "draws", "measured", "targets"}
    assert payload["scan"] == {"knob": "resection", "values": [0.1, 0.5, 0.9]}
    assert payload["limits"] == {
        "draws": MAX_DRAWS,
        "scalars": MAX_SCALARS,
        "scan_values": MAX_SCAN_VALUES,
        "coordinates": MAX_POPULATION_COORDINATES,
        "bins": MAX_BINS,
        "knobs": 16,
    }
    assert [plot["kind"] for plot in payload["plots"]] == [
        "box",
        "box",
        "histogram",
        "histogram",
        "histogram",
    ]
    for contract in ("panel/2", "populationpanel/2", None):
        with pytest.raises(ContractError, match="populationpanel/1"):
            population_from_payload({**payload, "contract": contract})


def _legacy_payload(value: Any) -> Any:
    """Express the current payload in the format of the 0.66 record."""
    if isinstance(value, dict):
        if value.get("contract") == "figure/1" and "fonts" in value:
            # The old payload used one size for both titles. Verify the new
            # fields before projecting them back onto the legacy title.
            fonts = value["fonts"].copy()
            assert fonts["title"] == 25.0
            assert fonts.pop("plot_title") == 20.0
            if not value.get("title") and any(p.get("title") for p in value["plots"]):
                fonts["title"] = 20.0
            value = {**value, "fonts": fonts}
        return {
            k: _legacy_payload(v)
            for k, v in value.items()
            if k not in ("icon", "controls")
        }
    if isinstance(value, list):
        return [_legacy_payload(v) for v in value]
    return value


def test_an_optional_knob_is_left_out_of_panel_2() -> None:
    # the payloads of the example panels are the ones recorded before the
    # population panels, byte for byte, without the key of an optional knob;
    # the examples name icons since (`Knob.icon`, sbmlsim 0.68), which a knob
    # without an icon leaves out, and every page of an app carries where it
    # draws the controls of its figure (`AppPage.controls`, sbmlsim 0.69), the
    # two keys the payloads gained before separate plot title sizes
    recorded = RECORD.read_text(encoding="utf-8")
    assert '"optional"' not in recorded
    assert '"icon"' not in recorded
    current = payloads()
    assert '"icon": "pill"' in dumps(current)
    assert dumps(_legacy_payload(current)) == recorded
    knob = Knob(id="v", label="volume", min=1.0, max=2.0, default=1.5, optional=True)
    assert knob.model_dump()["optional"] is True
    assert (
        "optional" not in Knob(id="v", label="v", min=1, max=2, default=1).model_dump()
    )


def _optional() -> Knob:
    return Knob(
        id="volume", label="volume", min=1.0, max=2.0, default=1.5, optional=True
    )


def test_an_optional_knob_belongs_to_a_population() -> None:
    simulation = PanelSimulation(end=10.0)
    with pytest.raises(ValidationError, match=r"'volume'.*optional"):
        Panel(
            id="p",
            title="p",
            knobs=(_optional(),),
            curves=(PanelCurve(id="C", label="C"),),
            simulation=simulation,
        )
    with pytest.raises(ValidationError, match=r"'volume'.*optional"):
        MapPanel(
            id="m",
            title="m",
            geometry=MapGeometry(rings=((((0, 0), (1, 0), (0, 1)),),), ids=("z",)),
            readouts=(MapReadout(id="r", label="r", targets=("C",)),),
            knobs=(_optional(),),
            simulation=simulation,
        )
    with pytest.raises(ValidationError, match=r"'volume'.*optional"):
        ExperimentFigure(
            id="f", title="f", experiment="E", figure="Fig1", knobs=(_optional(),)
        )
    with pytest.raises(ValidationError, match=r"'volume'.*optional.*target"):
        Knob(
            id="volume",
            label="volume",
            target="V",
            min=1.0,
            max=2.0,
            default=1.5,
            optional=True,
        )


def test_an_optional_knob_is_refused_by_a_live_figure() -> None:
    from sbmlsim.panel import LiveFigure

    with pytest.raises(ValidationError, match=r"'volume'.*optional"):
        LiveFigure(
            id="f",
            title="f",
            spec={"contract": "figure/1", "plots": []},
            bindings=(),
            simulations={},
            knobs=(_optional(),),
        )


def test_the_limits() -> None:
    with pytest.raises(ValidationError, match=str(MAX_DRAWS)):
        _population(n=257)
    many = tuple(
        PanelScalar(id=f"s{k}", formula="max(C)") for k in range(MAX_SCALARS + 1)
    )
    with pytest.raises(ValidationError, match="scalars"):
        _with(scalars=many)
    values = tuple(0.1 + 0.8 * k / 16 for k in range(17))
    with pytest.raises(ValidationError, match="16"):
        _scan(*values)
    # n=256 with 17 values over 16 refuses on the scan
    with pytest.raises(ValidationError, match="values"):
        _with(
            population=_population(n=256), scan={"knob": "resection", "values": values}
        )
    # the most simulations of a population, its most patients times its most
    # values of the scan
    largest = _with(population=_population(n=256), scan=_scan(*values[:16]))
    assert largest.population.n * len(largest.scan.values) == 4096


def test_the_scan_is_a_range_knob_of_the_panel() -> None:
    choice = Knob(
        id="sex",
        label="sex",
        target="SEX",
        kind="choice",
        choices=(Choice(label="male", value=0), Choice(label="female", value=1)),
        default=0,
    )
    with pytest.raises(ValidationError, match=r"'sex'.*range"):
        _with(knobs=(*RISK.knobs, choice), scan=_scan(0.0, 1.0, knob="sex"))
    with pytest.raises(ValidationError, match=r"'liver_volume'.*optional"):
        _with(scan=_scan(1000.0, 2000.0, knob="liver_volume"))
    with pytest.raises(ValidationError, match=r"'height'.*knobs"):
        _with(scan=_scan(1.0, knob="height"))
    with pytest.raises(ValidationError, match=r"0\.95.*bounds"):
        _with(scan=_scan(0.1, 0.95))
    with pytest.raises(ValidationError, match=r"\[0\.5\].*twice"):
        _with(scan=_scan(0.1, 0.5, 0.5))


def test_a_scan_knob_without_a_target_enters_through_the_targets() -> None:
    resection = Knob(
        id="resection", label="resection", unit=PERCENT, min=0, max=90, default=50
    )
    knobs = (*RISK.knobs[:3], resection)
    targets = {**RISK.population.targets, "resection_rate": "resection/100"}
    panel = _with(
        knobs=knobs,
        population=_population(targets=targets),
        scan=_scan(10.0, 50.0, 90.0),
    )
    assert panel.scan.knob == "resection"
    # a knob without a target which nothing reads is refused
    with pytest.raises(ValidationError, match=r"'resection'.*reads"):
        _with(knobs=knobs, scan=_scan(10.0, 50.0, 90.0))


def test_the_seed_is_one_the_designs_of_the_core_take() -> None:
    """A seed above 64 bits is refused where it is declared, not by a request."""
    from sbmlsim.serve.population import population_scores

    assert MAX_SEED == 2**64 - 1
    largest = _with(population=_population(seed=MAX_SEED))
    assert population_scores(largest).shape == (RISK.population.n, 5)
    with pytest.raises(ValidationError, match="less than or equal to 1844674407"):
        _population(seed=2**64)


def test_no_draw_reads_the_knob_of_the_scan() -> None:
    """The patients are the same at every value of the scan."""
    # a parameter of a distribution
    draws = (
        RISK.population.draws[0],
        LogNormal(name="PVKG", s=0.1, scale="40 + 10*resection"),
        RISK.population.draws[2],
    )
    with pytest.raises(
        ValidationError,
        match=r"draw 'PVKG' of the population panel 'risk' reads the knob "
        r"'resection' of its scan by a parameter of its distribution",
    ):
        _with(population=_population(draws=draws))
    # the lookup of a multivariate normal
    with pytest.raises(
        ValidationError,
        match=r"draw 'LIVVOLKG' of the population panel 'risk' reads the knob "
        r"'age' of its scan by its lookup",
    ):
        _with(scan=_scan(30.0, 60.0, knob="age"))
    # the known value of a measured quantity
    with pytest.raises(
        ValidationError,
        match=r"draw 'LIVVOLKG' of the population panel 'risk' reads the knob "
        r"'bw' of its scan by its measured value",
    ):
        _with(scan=_scan(60.0, 90.0, knob="bw"))
    # a target of the population reads it
    targets = {**RISK.population.targets, "DOSE": "resection"}
    assert _with(population=_population(targets=targets)).scan.knob == "resection"


def test_a_population_simulates_explicit_times() -> None:
    with pytest.raises(ValidationError, match="'times'"):
        _with(simulation=PanelSimulation(end=15.0))
    dose = Knob(id="dose", label="dose", target="DOSE", min=0, max=10, default=1)
    interval = Knob(id="tau", label="tau", min=1, max=10, default=5)
    for simulation, knobs, refused in (
        (
            RISK.simulation.model_copy(
                update={
                    "dosing": (PanelDosing(target="DOSE", dose="dose", interval="tau"),)
                }
            ),
            (*RISK.knobs, dose, interval),
            "a dosing protocol",
        ),
        (
            RISK.simulation.model_copy(update={"uncertainty": PanelUncertainty()}),
            RISK.knobs,
            "an uncertainty",
        ),
        (
            RISK.simulation.model_copy(update={"steady_state": PanelSteadyState()}),
            RISK.knobs,
            "a steady state",
        ),
    ):
        with pytest.raises(
            ValidationError,
            match=f"panel 'risk' has {refused}, which a population does not simulate",
        ):
            _with(simulation=simulation, knobs=knobs)


def test_plots_name_scalars_and_draws() -> None:
    with pytest.raises(ValidationError, match=r"'nope'.*scalars"):
        _with(plots=(ScalarBoxPlot(scalar="nope"),))
    with pytest.raises(ValidationError, match=r"'FUPTAKE'.*scalars"):
        _with(plots=(ScalarBoxPlot(scalar="FUPTAKE"),))
    with pytest.raises(ValidationError, match=r"'R15'.*draws"):
        _with(plots=(DrawHistogram(draw="R15"),))
    with pytest.raises(ValidationError, match="bins"):
        DrawHistogram(draw="FUPTAKE", bins=MAX_BINS + 1)
    assert DrawHistogram(draw="FUPTAKE").bins == DEFAULT_BINS
    with pytest.raises(ValidationError, match="y_min"):
        ScalarBoxPlot(scalar="R15", y_min=1.0, y_max=0.0)
    with pytest.raises(ValidationError, match="plots"):
        _with(plots=())


def test_the_ids_of_knobs_scalars_and_draws_are_distinct() -> None:
    with pytest.raises(ValidationError, match="'bw'"):
        _with(scalars=(*RISK.scalars, PanelScalar(id="bw", formula="max(C)")))
    with pytest.raises(ValidationError, match="'FUPTAKE'"):
        _with(scalars=(*RISK.scalars, PanelScalar(id="FUPTAKE", formula="max(C)")))
    with pytest.raises(ValidationError, match="'R15'"):
        _with(scalars=(*RISK.scalars, PanelScalar(id="R15", formula="max(C)")))
    with pytest.raises(ValidationError, match="'bw'"):
        _with(knobs=(*RISK.knobs, RISK.knobs[0]))
    for reserved in ("known_x", "score_1", f"{DRAW_PREFIX}x"):
        with pytest.raises(ValidationError, match=reserved):
            _with(scalars=(*RISK.scalars, PanelScalar(id=reserved, formula="max(C)")))
        knob = Knob(id=reserved, label="x", target="X", min=0, max=1, default=0)
        with pytest.raises(ValidationError, match=reserved):
            _with(knobs=(*RISK.knobs, knob))
    with pytest.raises(ValidationError, match="SId"):
        PanelScalar(id="R 15", formula="max(C)")


def test_a_target_is_set_once() -> None:
    with pytest.raises(ValidationError, match=r"'BW'.*knob 'bw'"):
        _with(population=_population(targets={**RISK.population.targets, "BW": "70"}))
    preinit = RISK.simulation.model_copy(update={"preinit": {"plasma": 1.0}})
    with pytest.raises(ValidationError, match=r"'plasma'.*preinit"):
        _with(simulation=preinit)
    derived = RISK.simulation.model_copy(update={"derived": {"FVli": "bw / 1000"}})
    with pytest.raises(ValidationError, match=r"'FVli'.*derived"):
        _with(simulation=derived)
    with pytest.raises(ValidationError, match="SId"):
        _population(targets={"not an id": "1"})
    with pytest.raises(ValidationError, match=r"'DOSE'.*formula"):
        _population(targets={"DOSE": " "})


def test_the_draws_name_knobs_of_the_panel() -> None:
    lookup = MultivariateNormal(
        names=("LIVVOLKG", "LIVBFKG"),
        by=Lookup(knob="height", edges=(50.0,), tables=LIVER_TABLES),
    )
    with pytest.raises(ValidationError, match="'height'"):
        _with(population=_population(draws=(RISK.population.draws[0], lookup)))
    with pytest.raises(ValidationError, match=r"'VOLUME'.*draw"):
        _with(
            population=_population(
                measured=(Measured(name="VOLUME", value="liver_volume / bw", cv=0.05),)
            )
        )
    with pytest.raises(ValidationError, match="draws"):
        _population(draws=())


def test_the_run_panel_reads_the_selections_of_the_scalars() -> None:
    assert RISK.selections() == ("C",)
    run = RISK.run_panel()

    assert isinstance(run, Panel)
    assert [c.id for c in run.curves] == [
        "C",
        "panel_draw__FUPTAKE",
        "panel_draw__PVKG",
        "panel_draw__LIVVOLKG",
        "panel_draw__LIVBFKG",
    ]
    assert all(curve.unit is None for curve in run.curves)
    assert run.knobs == RISK.knobs
    assert run.simulation == RISK.simulation
    assert (run.id, run.title, run.subtitle) == (RISK.id, RISK.title, RISK.subtitle)


def test_the_compiled_population_is_kept_on_the_panel() -> None:
    compiled = RISK.compiled()

    assert compiled is RISK.compiled()
    assert list(compiled.draws) == ["FUPTAKE", "PVKG", "LIVVOLKG", "LIVBFKG"]
    assert compiled.optional == ("liver_volume",)
    assert compiled.model_symbols == frozenset({"COBW", "FQh"})
    # a copy of other targets compiles them, the cache is no part of the value
    other = RISK.model_copy(
        update={"population": _population(targets={"f_uptake": "FUPTAKE"})}
    )
    assert dict(other.compiled().targets) == {"f_uptake": "FUPTAKE"}
    assert dict(RISK.compiled().targets) == dict(RISK.population.targets)
    assert pickle.loads(pickle.dumps(RISK)) == RISK
    assert pickle.loads(pickle.dumps(RISK)).compiled().payload() == compiled.payload()


def test_a_formula_which_is_no_math_is_refused_where_it_is_declared() -> None:
    with pytest.raises(ValidationError, match=r"scalar 'bad'.*is not read"):
        _with(
            scalars=(PanelScalar(id="bad", formula="max(C"),),
            plots=(ScalarBoxPlot(scalar="bad"),),
        )
    targets = {**RISK.population.targets, "DOSE": "0.5*"}
    with pytest.raises(ValidationError, match=r"'0\.5\*'.*no math"):
        _with(population=_population(targets=targets))


def test_a_knob_is_read_by_the_symbols_of_the_formulas() -> None:
    # a function of a formula is no symbol of it: a knob of its name which
    # nothing reads is refused
    exp = Knob(id="exp", label="exp", min=0, max=1, default=0)
    with pytest.raises(ValidationError, match=r"'exp'.*nothing reads it"):
        _with(knobs=(*RISK.knobs, exp))
    # the flag of an optional knob reads it
    flagged = Knob(id="height", label="h", min=1, max=2, default=1.5, optional=True)
    targets = {**RISK.population.targets, "DOSE": "0.5*bw*(1 + 0*known_height)"}
    panel = _with(knobs=(*RISK.knobs, flagged), population=_population(targets=targets))
    assert panel.knobs[-1].id == "height"
    # a scalar reads a knob
    age = _with(
        scalars=(*RISK.scalars, PanelScalar(id="old", formula="age > 65")),
        population=_population(
            draws=(
                RISK.population.draws[0],
                MultivariateNormal(
                    names=("LIVVOLKG", "LIVBFKG"), table=LIVER_TABLES[0]
                ),
            )
        ),
    )
    assert age.scalars[-1].id == "old"


def test_an_optional_knob_which_nothing_reads_is_refused() -> None:
    height = Knob(id="height", label="h", min=1, max=2, default=1.5, optional=True)
    with pytest.raises(ValidationError, match=r"'height'.*nothing reads it"):
        _with(knobs=(*RISK.knobs, height))


def test_the_cache_is_safe_on_two_threads(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading
    import time

    import sbmlsim.population.compiler as compiler

    real = compiler.compile_population

    def slow(*args: Any, **kwargs: Any) -> Any:
        time.sleep(0.002)
        return real(*args, **kwargs)

    monkeypatch.setattr(compiler, "compile_population", slow)
    panel = _with()
    # the copy shares the cache of the panel (`model_copy` keeps the private
    # attributes as they are) and compiles other targets
    copy = panel.model_copy(
        update={"population": _population(targets={"f_uptake": "FUPTAKE"})}
    )
    wrong: list[str] = []

    def compile_often(one: PopulationPanel) -> None:
        for _ in range(25):
            if dict(one.compiled().targets) != dict(one.population.targets):
                wrong.append(one.id)

    threads = [
        threading.Thread(target=compile_often, args=(one,))
        for one in (panel, copy, panel, copy)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert wrong == []
    # a value is computed once for the fields of a panel
    assert panel.compiled() is panel.compiled()


#: the tables of the liver volume and the blood flow of the NHANES classes of
#: age, a stand in of the ones of the ICG package
NHANES_TABLES = tuple(
    MvnTable(mean=(m, m), covariance=((16.0, 6.0), (6.0, 25.0)))
    for m in (22.0, 20.0, 18.0)
)

#: the classes of the cirrhosis of the CTP score, a stand in of
#: `pkpdsim.impairment.CIRRHOSIS`
CIRRHOSIS_ABC = (("A", 0.3), ("B", 0.6), ("C", 0.9))


def icg_panel() -> PopulationPanel:
    """The declaration of the ICG package of the plan."""
    return PopulationPanel(
        id="risk",
        title="Risk of liver failure after hepatectomy",
        knobs=(
            Knob(
                id="cirrhosis",
                label="cirrhosis",
                unit=PERCENT,
                min=0,
                max=90,
                default=0,
                choices=(
                    Choice(label="none", value=0),
                    *(
                        Choice(label=f"CTP {k}", value=100 * v)
                        for k, v in CIRRHOSIS_ABC
                    ),
                ),
            ),
            Knob(
                id="bw",
                label="body weight",
                target="BW",
                unit="kg",
                min=30,
                max=140,
                default=75,
            ),
            Knob(id="age", label="age", unit=YEAR, min=18, max=84, default=50),
            Knob(
                id="liver_volume",
                label="liver volume",
                unit="ml",
                min=500,
                max=3000,
                default=1500,
                optional=True,
            ),
            Knob(
                id="liver_bloodflow",
                label="hepatic blood flow",
                unit="ml/min",
                min=500,
                max=3000,
                default=1500,
                optional=True,
            ),
            Knob(
                id="resection",
                label="resection",
                unit=PERCENT,
                min=0,
                max=90,
                default=50,
            ),
        ),
        simulation=PanelSimulation(
            end=15.0,
            output="times",
            times=(*np.linspace(0, 2, 241), *np.linspace(2, 15, 131)[1:]),
        ),
        population=PanelPopulation(
            n=100,
            seed=7,
            draws=(
                LogNormal(
                    name="FOATP1B3", s=0.5677538925680843, scale=0.85114545611249
                ),
                MultivariateNormal(
                    names=("LIVVOLKG", "LIVBFKG"),
                    by=Lookup(knob="age", edges=(40.0, 65.0), tables=NHANES_TABLES),
                ),
            ),
            measured=(
                Measured(name="LIVVOLKG", value="liver_volume / bw", cv=0.05),
                Measured(name="LIVBFKG", value="liver_bloodflow / bw", cv=0.05),
            ),
            targets={
                "LI__f_oatp1b3": "FOATP1B3",
                "FVli": "LIVVOLKG/1000",
                "f_bloodflow": "LIVBFKG/(COBW*60*FQh)",
                "IVDOSE_icg": "0.5*bw",
                "f_tissue_loss": "cirrhosis/100",
                "f_shunts": "cirrhosis/100",
                "resection_rate": "resection/100",
            },
        ),
        scan=PanelScanAxis(
            knob="resection", values=tuple(float(k) for k in range(10, 100, 10))
        ),
        scalars=(
            PanelScalar(
                id="R15",
                formula="at(Cve_icg, 15) / loglinear_intercept(Cve_icg, 2, 15)",
                label="R15",
            ),
            PanelScalar(
                id="p_survival",
                label="survival",
                formula=(
                    "1/(1 + exp(-0.6900440637259828*(-24.598681860905426*R15^2 + "
                    "1.736028453025909) + -1.315540286304538))"
                ),
            ),
        ),
        plots=(
            ScalarBoxPlot(scalar="R15"),
            ScalarBoxPlot(scalar="p_survival", y_min=0, y_max=1),
            DrawHistogram(draw="FOATP1B3"),
            DrawHistogram(draw="LIVVOLKG"),
            DrawHistogram(draw="LIVBFKG"),
        ),
    )


def test_the_declaration_of_the_icg_package_is_accepted() -> None:
    panel = icg_panel()
    assert panel.selections() == ("Cve_icg",)
    assert panel.compiled().optional == ("liver_volume", "liver_bloodflow")
    assert (
        population_from_payload(json.loads(json.dumps(population_payload(panel))))
        == panel
    )


def test_the_population_panel_is_a_part_of_a_page() -> None:
    import typing

    from sbmlsim.panel import PagePart

    assert PopulationPanel in typing.get_args(PagePart.__value__)


def test_a_normal_draw_reads_knobs_too() -> None:
    draw = Normal(name="HEIGHT", mean="170 + age/10", sd=5.0)
    panel = _with(population=_population(draws=(*RISK.population.draws, draw)))
    assert "HEIGHT" in panel.compiled().draws
    assert re.search(r"\bage\b", panel.compiled().draws["HEIGHT"])
