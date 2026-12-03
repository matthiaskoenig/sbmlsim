"""The panel declaration of a model, its `panel/2` and its `app/1` contract."""

import ast
import json
import math
import pickle
import re
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, override

import pytest
from pydantic import ValidationError

from sbmlsim.panel import (
    APP_CONTRACT,
    CONTRACT,
    KNOB_ICONS,
    MAX_BANDS,
    MAX_CURVES,
    MAX_DRAWS,
    MAX_END,
    MAX_FIGURE_BYTES,
    MAX_GRID,
    MAX_KNOBS,
    MAX_POINTS,
    MAX_SCAN_VALUES,
    MAX_SEED,
    App,
    AppFigure,
    AppPage,
    AppVariant,
    Choice,
    ContractError,
    Knob,
    PageScan,
    Panel,
    PanelBand,
    PanelCurve,
    PanelData,
    PanelSimulation,
    PanelUncertainty,
    Scenario,
    app_from_payload,
    app_payload,
    panel_from_payload,
    panel_payload,
)

EGFR = Knob(
    id="egfr",
    label="renal function",
    target="f_renal_function",
    unit="dimensionless",
    kind="range",
    min=0.2,
    max=1.0,
    steps=5,
    default=1.0,
)
DOSE = Knob(
    id="dose",
    label="dose",
    target="PODOSE_hctz",
    unit="mg",
    kind="choice",
    choices=(Choice(label="12.5 mg", value=12.5), Choice(label="25 mg", value=25.0)),
    default=25.0,
)

#: the activity of one allele of CYP2C9, an input of the formula of a derived
#: target and of no entity of its own, as a range with named stops
ALLELE1 = Knob(
    id="a1",
    label="activity of allele 1",
    unit="percent",
    kind="range",
    min=0.0,
    max=100.0,
    steps=3,
    choices=(Choice(label="*1", value=100.0), Choice(label="*3", value=10.0)),
    default=100.0,
)
ALLELE2 = ALLELE1.model_copy(update={"id": "a2", "label": "activity of allele 2"})


@pytest.fixture
def panel() -> Panel:
    return Panel(
        id="renal",
        title="Hydrochlorothiazide in renal impairment",
        subtitle="the plasma concentration over the renal function",
        x_label="time",
        y_min=0.001,
        y_max=1.0,
        x_max=24.0,
        bands=(PanelBand(low=0.005, high=0.015, label="Therapeutic range"),),
        knobs=(EGFR, DOSE, ALLELE1, ALLELE2),
        curves=(
            PanelCurve(
                id="[Cve_hctz]",
                label="hydrochlorothiazide plasma",
                unit="mmol/l",
                scale="log",
            ),
        ),
        data=(
            PanelData(
                id="beermann1976",
                label="Beermann 1976",
                curve="[Cve_hctz]",
                dataset="Beermann1976_Fig2",
                x="time",
                y="mean",
                yerr="mean_sd",
                sel={"label": "hctz5po_4"},
                conversion="1/(297.7 g/mole)",
                unit="mmol/l",
            ),
        ),
        simulation=PanelSimulation(
            variant="default",
            end=24.0,
            points=200,
            x_unit="hr",
            preinit={"BW": 75.0},
            derived={"f_cyp2c9": "(a1 + a2) / 2 / 100"},
        ),
    )


@pytest.fixture
def app() -> App:
    return App(
        title="Hydrochlorothiazide",
        subtitle="the model of hydrochlorothiazide and its clinical questions",
        pages=(
            AppPage(
                id="renal",
                title="Renal impairment",
                panels=("renal", "tubular"),
                scenarios=(
                    Scenario(
                        id="healthy", label="healthy, 25 mg", values={"dose": 25.0}
                    ),
                    Scenario(
                        id="severe",
                        label="severe impairment, 12.5 mg",
                        values={"egfr": 0.2, "dose": 12.5},
                    ),
                ),
            ),
            AppPage(id="pk", title="Pharmacokinetics", panels=("pk",)),
        ),
        variants=(
            AppVariant(id="default", label="healthy"),
            AppVariant(id="impaired", label="renal impairment"),
        ),
        citation="König et al. (2026)",
        doi="10.5281/zenodo.0000000",
        licenses=("CC BY-SA 4.0", "MIT"),
    )


@pytest.fixture
def minimal() -> Panel:
    """A panel of the required fields only, so the defaults round trip too."""
    return Panel(
        id="decay",
        title="decay",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        simulation=PanelSimulation(end=10.0),
    )


def test_range_knob_values_are_its_grid() -> None:
    knob = Knob(
        id="egfr",
        label="renal function",
        target="f_renal_function",
        unit="dimensionless",
        kind="range",
        min=0.2,
        max=1.0,
        steps=5,
        default=1.0,
    )
    assert knob.values(None) == (0.2, 0.4, 0.6, 0.8, 1.0)
    assert knob.values(3) == (0.2, 0.6, 1.0)


def test_a_choice_knob_of_more_choices_than_a_grid_holds_is_refused() -> None:
    """A grid over a choice knob runs its choices, which `MAX_GRID` bounds."""

    def knob(count: int) -> Knob:
        return Knob(
            id="stage",
            label="stage",
            target="f_stage",
            kind="choice",
            choices=tuple(
                Choice(label=str(index), value=float(index)) for index in range(count)
            ),
            default=0.0,
        )

    assert len(knob(MAX_GRID).choices) == MAX_GRID
    with pytest.raises(ValidationError) as error:
        knob(MAX_GRID + 1)
    assert (
        f"The choice knob 'stage' has {MAX_GRID + 1} choices, more than the "
        f"{MAX_GRID} points of a grid over it (`MAX_GRID`)."
    ) in str(error.value)


def test_a_grid_of_one_point_is_the_lower_bound() -> None:
    assert EGFR.values(1) == (0.2,)


def test_choice_knob_values_are_its_choices() -> None:
    knob = Knob(
        id="dose",
        label="dose",
        target="PODOSE_hctz",
        unit="mg",
        kind="choice",
        choices=(
            Choice(label="12.5 mg", value=12.5),
            Choice(label="25 mg", value=25.0),
        ),
        default=25.0,
    )
    assert knob.values(None) == (12.5, 25.0)
    assert knob.values(8) == (12.5, 25.0)


def test_a_range_knob_without_bounds_is_refused() -> None:
    with pytest.raises(ValidationError, match="bounds"):
        Knob(id="egfr", label="x", target="t", kind="range", default=1.0)


def test_a_knob_default_outside_its_range_is_refused() -> None:
    with pytest.raises(ValidationError, match="default"):
        Knob(
            id="egfr",
            label="x",
            target="t",
            kind="range",
            min=0.2,
            max=1.0,
            default=2.0,
        )


@pytest.mark.parametrize(
    ("build", "match"),
    [
        (
            lambda: Knob(id="k", label="x", target="t", kind="choice", default=1.0),
            "choices",
        ),
        (
            lambda: Knob(
                id="k",
                label="x",
                target="t",
                kind="choice",
                choices=(Choice(label="one", value=1.0),),
                default=2.0,
            ),
            "default",
        ),
        (
            lambda: Knob(id="k", label="x", target="t", min=1.0, max=1.0, default=1.0),
            "min < max",
        ),
    ],
)
def test_an_incoherent_knob_is_refused(build: Callable[[], Knob], match: str) -> None:
    with pytest.raises(ValidationError, match=match):
        build()


@pytest.mark.parametrize(
    "dataset",
    [
        "../../etc/passwd",
        "/etc/passwd",
        "data/Beermann1976_Fig2",
        "data\\Beermann1976_Fig2",
        "Beermann1976_Fig2.tsv",
        ".Beermann1976_Fig2",
        "..",
        ".",
        "",
        "Beermann 1976",
    ],
)
def test_a_dataset_which_is_no_dataset_id_is_refused(dataset: str) -> None:
    """A dataset is the id of a figure or a table and never a path."""
    with pytest.raises(ValidationError, match="no dataset"):
        PanelData(id="d", label="d", dataset=dataset, x="time", y="mean")


def test_the_curve_of_a_series_is_its_own_id_without_one() -> None:
    series = PanelData(id="[S1]", label="S1", dataset="Study2000_Fig1", x="t", y="mean")
    assert series.curve is None
    assert series.curve_id == "[S1]"
    assert series.model_copy(update={"curve": "[S2]"}).curve_id == "[S2]"


def test_two_series_of_one_curve_are_accepted_and_of_one_id_are_not() -> None:
    """A panel shows two studies under one curve, with distinct ids."""
    first = PanelData(
        id="study2000",
        label="Study 2000",
        curve="[S1]",
        dataset="Study2000_Fig1",
        x="t",
        y="mean",
    )
    second = first.model_copy(update={"id": "study2010", "label": "Study 2010"})
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        data=(first, second),
        simulation=PanelSimulation(end=1.0),
    )
    assert [series.curve_id for series in panel.data] == ["[S1]", "[S1]"]
    with pytest.raises(ValidationError, match="study2000"):
        Panel(
            id="p",
            title="p",
            curves=(PanelCurve(id="[S1]", label="S1"),),
            data=(first, first),
            simulation=PanelSimulation(end=1.0),
        )


def test_a_series_which_names_a_curve_the_panel_has_not_is_refused() -> None:
    """A curve which is no curve of the panel would be a unit of its own."""
    series = PanelData(
        id="study2000",
        label="Study 2000",
        curve="[S2]",
        dataset="Study2000_Fig1",
        x="t",
        y="mean",
    )
    with pytest.raises(ValidationError, match=r"\[S2\]") as error:
        Panel(
            id="p",
            title="p",
            curves=(PanelCurve(id="[S1]", label="S1"),),
            data=(series,),
            simulation=PanelSimulation(end=1.0),
        )
    message = str(error.value)
    assert "study2000" in message
    assert "[S1]" in message


def test_a_series_whose_own_id_is_no_curve_of_the_panel_is_accepted() -> None:
    """Only a `curve` which is set is a reference to a curve of the panel."""
    series = PanelData(
        id="study2000", label="Study 2000", dataset="Study2000_Fig1", x="t", y="mean"
    )
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1", unit="mM"),),
        data=(series,),
        simulation=PanelSimulation(end=1.0),
    )
    assert panel.series_unit(series) is None


def test_the_unit_of_a_series_is_the_one_of_its_curve_and_else_its_own() -> None:
    series = PanelData(
        id="study2000",
        label="Study 2000",
        curve="[S1]",
        dataset="Study2000_Fig1",
        x="t",
        y="mean",
    )
    without = PanelCurve(id="[S1]", label="S1")
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1", unit="mM"),),
        data=(series,),
        simulation=PanelSimulation(end=1.0),
    )
    assert panel.series_unit(series) == "mM"
    assert panel.series_unit(series.model_copy(update={"unit": "uM"})) == "uM"
    assert panel.model_copy(update={"curves": (without,)}).series_unit(series) is None


def test_the_state_a_series_was_measured_at_round_trips_through_the_payload() -> None:
    """A series names the state of two knobs it was measured under."""
    dose = Knob(
        id="dose",
        label="dose",
        target="PODOSE_hctz",
        unit="mg",
        kind="choice",
        choices=(Choice(label="25 mg", value=25.0), Choice(label="50 mg", value=50.0)),
        default=25.0,
    )
    impairment = Knob(
        id="impairment",
        label="renal function",
        target="f_renal_function",
        kind="choice",
        choices=(Choice(label="normal", value=1.0), Choice(label="severe", value=0.08)),
        default=1.0,
    )
    series = PanelData(
        id="study2000",
        label="Study 2000",
        curve="[S1]",
        dataset="Study2000_Fig1",
        x="t",
        y="mean",
        at={"impairment": 0.08, "dose": 50.0},
    )
    panel = Panel(
        id="p",
        title="p",
        knobs=(dose, impairment),
        curves=(PanelCurve(id="[S1]", label="S1"),),
        data=(series,),
        simulation=PanelSimulation(end=1.0),
    )
    payload = panel_payload(panel)
    assert payload["data"][0]["at"] == {"impairment": 0.08, "dose": 50.0}
    assert panel_from_payload(payload) == panel


def test_a_selection_of_a_missing_value_round_trips_through_the_payload() -> None:
    """`None` selects the rows without a value, JSON `null`, e.g. a mean."""
    series = PanelData(
        id="study2000",
        label="Study 2000",
        curve="[S1]",
        dataset="Study2000_Fig1",
        x="t",
        y="mean",
        sel={"label": "po", "individual": None},
    )
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        data=(series,),
        simulation=PanelSimulation(end=1.0),
    )
    payload = json.loads(json.dumps(panel_payload(panel)))
    assert payload["data"][0]["sel"] == {"label": "po", "individual": None}
    assert panel_from_payload(payload) == panel


def test_a_series_without_a_state_is_drawn_at_every_state() -> None:
    """Data of a condition the panel does not vary states no condition."""
    series = PanelData(
        id="study2000", label="Study 2000", dataset="Study2000_Fig1", x="t", y="mean"
    )
    assert series.at is None
    payload = panel_payload(
        Panel(
            id="p",
            title="p",
            knobs=(DOSE,),
            curves=(PanelCurve(id="study2000", label="S1"),),
            data=(series,),
            simulation=PanelSimulation(end=1.0),
        )
    )
    assert payload["data"][0]["at"] is None


def _measured_at(at: dict[str, float]) -> Panel:
    """A panel of a choice knob and a range knob whose series names `at`."""
    return Panel(
        id="p",
        title="p",
        knobs=(EGFR, DOSE),
        curves=(PanelCurve(id="[S1]", label="S1"),),
        data=(
            PanelData(
                id="study2000",
                label="Study 2000",
                curve="[S1]",
                dataset="Study2000_Fig1",
                x="t",
                y="mean",
                at=at,
            ),
        ),
        simulation=PanelSimulation(end=1.0),
    )


@pytest.mark.parametrize(
    ("at", "knob", "match"),
    [
        ({"weight": 75.0}, "weight", "does not declare"),
        ({"egfr": 0.2}, "egfr", "kind 'range' without stops"),
        ({"dose": 50.0}, "dose", "none of its choices"),
    ],
)
def test_a_state_which_is_no_choice_of_a_knob_is_refused(
    at: dict[str, float], knob: str, match: str
) -> None:
    """A series of such a state is a series which is drawn nowhere."""
    with pytest.raises(ValidationError, match=match) as error:
        _measured_at(at)
    message = str(error.value)
    assert "study2000" in message
    assert knob in message


def test_a_state_of_a_choice_of_a_knob_is_accepted() -> None:
    assert _measured_at({"dose": 12.5}).data[0].at == {"dose": 12.5}


#: the renal function as a range with named stops, e.g. the stages of an
#: impairment; the default 0.9 is no stop
STOPPED = EGFR.model_copy(
    update={
        "choices": (
            Choice(label="severe", value=0.2),
            Choice(label="moderate", value=0.5),
            Choice(label="normal", value=1.0),
        ),
        "default": 0.9,
    }
)


def test_a_range_knob_carries_named_stops_which_its_grid_ignores() -> None:
    knob = Knob.model_validate(STOPPED.model_dump())
    assert knob.kind == "range"
    assert [choice.label for choice in knob.choices] == ["severe", "moderate", "normal"]
    # the default need not be a stop and the grid is the one of `steps`
    assert knob.default == 0.9
    assert knob.values() == EGFR.values()
    assert knob.values(3) == EGFR.values(3)


@pytest.mark.parametrize("value", [0.1, 1.5])
def test_a_stop_outside_the_range_of_its_knob_is_refused(value: float) -> None:
    with pytest.raises(ValidationError, match="outside its bounds") as error:
        EGFR.model_validate(
            {**EGFR.model_dump(), "choices": [{"label": "off", "value": value}]}
        )
    assert f"[{value}]" in str(error.value)
    assert "'egfr'" in str(error.value)


def test_a_state_of_a_stop_of_a_range_knob_is_accepted() -> None:
    panel = Panel(
        id="p",
        title="p",
        knobs=(STOPPED, DOSE),
        curves=(PanelCurve(id="[S1]", label="S1"),),
        data=(
            PanelData(
                id="study2000",
                label="Study 2000",
                curve="[S1]",
                dataset="Study2000_Fig1",
                x="t",
                y="mean",
                at={"egfr": 0.5, "dose": 25.0},
            ),
        ),
        simulation=PanelSimulation(end=1.0),
    )
    assert panel.data[0].at == {"egfr": 0.5, "dose": 25.0}
    assert panel_from_payload(panel_payload(panel)) == panel


def test_a_state_which_is_no_stop_of_a_range_knob_is_refused() -> None:
    """A point of the range which is no stop is no condition, the default neither."""
    for value in (0.9, 0.6):
        with pytest.raises(ValidationError, match="none of its stops") as error:
            Panel(
                id="p",
                title="p",
                knobs=(STOPPED,),
                curves=(PanelCurve(id="[S1]", label="S1"),),
                data=(
                    PanelData(
                        id="study2000",
                        label="Study 2000",
                        curve="[S1]",
                        dataset="Study2000_Fig1",
                        x="t",
                        y="mean",
                        at={"egfr": value},
                    ),
                ),
                simulation=PanelSimulation(end=1.0),
            )
        assert "[0.2, 0.5, 1.0]" in str(error.value)


def test_a_knob_without_a_target_feeds_the_formulas_of_derived_targets(
    panel: Panel,
) -> None:
    assert ALLELE1.target is None
    assert panel.simulation.derived == {"f_cyp2c9": "(a1 + a2) / 2 / 100"}
    payload = panel_payload(panel)
    assert payload["axes"][2]["target"] is None
    assert payload["simulation"]["derived"] == {"f_cyp2c9": "(a1 + a2) / 2 / 100"}
    assert panel_from_payload(payload) == panel
    assert PanelSimulation(end=1.0).derived == {}


@pytest.mark.parametrize(
    ("derived", "preinit", "match"),
    [
        ({"f-cyp2c9": "a1"}, {}, "'f-cyp2c9' is no SId"),
        ({"2f": "a1"}, {}, "'2f' is no SId"),
        ({"f_cyp2c9": "a1"}, {"f_cyp2c9": 1.0}, "pre-initialization"),
        ({"f_cyp2c9": "  "}, {}, "needs its formula"),
    ],
)
def test_a_derived_target_which_is_set_otherwise_or_is_no_target_is_refused(
    derived: dict[str, str], preinit: dict[str, float], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        PanelSimulation(end=1.0, derived=derived, preinit=preinit)


def test_a_derived_target_which_a_knob_sets_is_refused(panel: Panel) -> None:
    simulation = panel.simulation.model_copy(
        update={"derived": {"f_renal_function": "a1 / 100"}}
    )
    with pytest.raises(ValidationError, match="target of its knob 'egfr'") as error:
        Panel.model_validate({**panel.model_dump(), "simulation": simulation})
    assert "'renal'" in str(error.value)
    assert "'f_renal_function'" in str(error.value)


def test_the_label_of_the_value_axis_is_empty_without_one(panel: Panel) -> None:
    """A panel which declares none leaves that label to its renderer."""
    assert panel.y_label == ""
    labelled = panel.model_copy(update={"y_label": "plasma concentration"})
    payload = panel_payload(labelled)
    assert payload["panel"]["y_label"] == "plasma concentration"
    assert panel_from_payload(payload) == labelled
    assert panel_payload(panel)["panel"]["y_label"] == ""
    assert panel_from_payload(panel_payload(panel)).y_label == ""


def test_two_knobs_of_one_id_are_refused() -> None:
    with pytest.raises(ValidationError, match="egfr"):
        Panel(
            id="p",
            title="p",
            knobs=(EGFR, EGFR),
            curves=(PanelCurve(id="[S1]", label="S1"),),
            simulation=PanelSimulation(end=1.0),
        )


def test_two_curves_of_one_id_are_refused() -> None:
    curve = PanelCurve(id="[S1]", label="S1")
    with pytest.raises(ValidationError, match=r"\[S1\]"):
        Panel(
            id="p",
            title="p",
            curves=(curve, curve),
            simulation=PanelSimulation(end=1.0),
        )


def test_curves_which_declare_different_scales_are_refused() -> None:
    curves = (
        PanelCurve(id="[S1]", label="S1", scale="log"),
        PanelCurve(id="[S2]", label="S2"),
        PanelCurve(id="[S3]", label="S3", scale="log"),
    )
    with pytest.raises(
        ValidationError, match=r"'p'.*linear: \['\[S2\]'\]; log: \['\[S1\]', '\[S3\]'\]"
    ):
        Panel(id="p", title="p", curves=curves, simulation=PanelSimulation(end=1.0))
    # one scale, either of them, is one axis
    for scale in ("linear", "log"):
        same = tuple(curve.model_copy(update={"scale": scale}) for curve in curves)
        assert Panel(
            id="p", title="p", curves=same, simulation=PanelSimulation(end=1.0)
        )


@pytest.mark.parametrize(
    "simulation",
    [
        {"end": 1e9},
        {"end": MAX_END + 1.0},
        {"end": 0.0},
        {"end": 1.0, "points": 10**6},
        {"end": 1.0, "points": MAX_POINTS + 1},
    ],
)
def test_a_simulation_over_the_limits_is_refused(simulation: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        PanelSimulation(**simulation)


def test_a_simulation_at_the_limits_is_accepted() -> None:
    simulation = PanelSimulation(end=MAX_END, points=MAX_POINTS)
    assert (simulation.end, simulation.points) == (MAX_END, MAX_POINTS)


def test_a_panel_declares_the_draws_of_its_band_or_none() -> None:
    """The uncertainty says how many draws of the sample of the model it wants."""
    assert PanelSimulation(end=10.0).uncertainty is None
    declared = PanelUncertainty()
    assert (declared.draws, declared.max_draws, declared.level, declared.seed) == (
        16,
        64,
        0.9,
        0,
    )
    simulation = PanelSimulation(end=10.0, uncertainty=PanelUncertainty(draws=4))
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        simulation=simulation,
    )
    payload = panel_payload(panel)["simulation"]["uncertainty"]
    assert payload == {"draws": 4, "max_draws": 64, "level": 0.9, "seed": 0}
    assert panel_from_payload(panel_payload(panel)) == panel
    # a sample of the most draws is accepted, more than it holds is not
    assert PanelUncertainty(draws=MAX_DRAWS, max_draws=MAX_DRAWS).draws == MAX_DRAWS
    for over in (
        {"draws": 32, "max_draws": 16},
        {"draws": 0},
        {"max_draws": MAX_DRAWS + 1},
        {"level": 1.0},
        {"level": 0.0},
        {"seed": -1},
    ):
        with pytest.raises(ValidationError):
            PanelUncertainty(**over)


def test_the_time_axis_is_the_unit_of_the_model_without_an_x_unit() -> None:
    """`x_unit` is the unit the time axis of a result is delivered in."""
    assert PanelSimulation(end=10.0).x_unit is None
    # the end and the points stay in the time unit of the model, minutes here
    declared = PanelSimulation(end=1440.0, x_unit="hr")
    assert (declared.end, declared.x_unit) == (1440.0, "hr")
    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        simulation=declared,
    )
    assert panel_payload(panel)["simulation"]["x_unit"] == "hr"


def test_more_curves_than_the_limit_are_refused() -> None:
    curves = tuple(
        PanelCurve(id=f"[S{i}]", label=f"S{i}") for i in range(MAX_CURVES + 1)
    )
    with pytest.raises(ValidationError):
        Panel(id="p", title="p", curves=curves, simulation=PanelSimulation(end=1.0))


def test_a_panel_of_sixteen_knobs_is_accepted_and_of_more_is_refused() -> None:
    """A knob which is not gridded is one value, the grid bounds the work."""
    assert MAX_KNOBS == 16

    def knobs(n: int) -> tuple[Knob, ...]:
        return tuple(
            EGFR.model_copy(update={"id": f"k{i}", "target": f"p{i}"}) for i in range(n)
        )

    def build(n: int) -> Panel:
        return Panel(
            id="p",
            title="p",
            knobs=knobs(n),
            curves=(PanelCurve(id="[S1]", label="S1"),),
            simulation=PanelSimulation(end=1.0),
        )

    assert len(build(MAX_KNOBS).knobs) == MAX_KNOBS
    with pytest.raises(ValidationError, match="at most 16"):
        build(MAX_KNOBS + 1)


def test_the_limits_of_the_axes_are_none_without_one(minimal: Panel) -> None:
    assert (minimal.y_min, minimal.y_max, minimal.x_max) == (None, None, None)
    payload = panel_payload(minimal)["panel"]
    assert (payload["y_min"], payload["y_max"], payload["x_max"]) == (None, None, None)


@pytest.mark.parametrize(
    ("limits", "match"),
    [
        ({"y_min": 2.0, "y_max": 1.0}, "y_min < y_max"),
        ({"y_min": 1.0, "y_max": 1.0}, "y_min < y_max"),
        ({"y_min": 0.0}, "y_min=0.0 .* not positive"),
        ({"y_min": None, "y_max": -1.0}, "y_max=-1.0 .* not positive"),
        ({"x_max": 0.0}, "x_max=0.0 .* not positive"),
        ({"y_max": float("inf")}, "finite"),
        ({"x_max": float("nan")}, "finite"),
    ],
)
def test_limits_of_the_axes_which_are_no_axis_are_refused(
    panel: Panel, limits: dict[str, float | None], match: str
) -> None:
    """The curves of `panel` declare the `log` scale."""
    with pytest.raises(ValidationError, match=match) as error:
        Panel.model_validate({**panel.model_dump(), **limits})
    if "finite" not in match:
        assert "'renal'" in str(error.value)


@pytest.mark.parametrize("limit", ["y_min", "y_max"])
def test_a_y_limit_of_a_panel_without_curves_is_refused(
    minimal: Panel, limit: str
) -> None:
    """Its value axis has no unit, so no number is a limit of it."""
    without = {**minimal.model_dump(), "curves": []}
    assert Panel.model_validate({**without, "x_max": 5.0}).x_max == 5.0
    with pytest.raises(ValidationError, match="'decay' limits its value axis") as error:
        Panel.model_validate({**without, limit: 1.0})
    assert "draws no curve" in str(error.value)


def test_a_y_limit_of_zero_is_a_limit_of_a_linear_axis(minimal: Panel) -> None:
    limited = Panel.model_validate(
        {**minimal.model_dump(), "y_min": 0.0, "y_max": 5.0, "x_max": 8.0}
    )
    assert (limited.y_min, limited.y_max, limited.x_max) == (0.0, 5.0, 8.0)
    # a lower limit alone and an upper limit alone are limits as well
    assert Panel.model_validate({**minimal.model_dump(), "y_min": -1.0}).y_min == -1.0
    assert Panel.model_validate({**minimal.model_dump(), "y_max": -1.0}).y_max == -1.0


def test_a_panel_is_frozen_and_forbids_unknown_fields(panel: Panel) -> None:
    with pytest.raises(ValidationError):
        panel.title = "another title"
    with pytest.raises(ValidationError, match="legend"):
        Panel(
            id="p",
            title="p",
            curves=(PanelCurve(id="[S1]", label="S1"),),
            simulation=PanelSimulation(end=1.0),
            legend=True,
        )


def test_the_contract_of_a_panel_is_its_version() -> None:
    assert CONTRACT == "panel/2"


def test_the_payload_round_trips_a_panel_exactly(panel: Panel) -> None:
    payload = panel_payload(panel)
    assert payload["contract"] == "panel/2"
    assert panel_from_payload(payload) == panel


def test_the_payload_round_trips_a_minimal_panel_exactly(minimal: Panel) -> None:
    assert panel_from_payload(panel_payload(minimal)) == minimal


def test_the_icons_of_a_knob_are_a_fixed_set_of_names() -> None:
    """sbmlsim-web draws one drawing per name, so the list is part of the contract."""
    assert KNOB_ICONS == (
        "liver",
        "kidney",
        "heart",
        "blood-flow",
        "scalpel",
        "body-weight",
        "age",
        "sex",
        "pill",
        "clock",
        "food",
        "drug-interaction",
        "gene",
        "temperature",
        "pump",
        "oxygen",
    )
    for name in KNOB_ICONS:
        knob = Knob(id="k", label="k", min=0.0, max=1.0, default=0.5, icon=name)
        assert knob.icon == name


@pytest.mark.parametrize("icon", ["lung", "Liver", "blood_flow", "", " liver"])
def test_a_knob_refuses_an_icon_which_is_no_name_of_the_set(icon: str) -> None:
    with pytest.raises(ValidationError) as error:
        Knob(id="flow", label="flow", min=0.0, max=1.0, default=0.5, icon=icon)
    message = str(error.value)
    assert f"The knob 'flow' names the icon '{icon}'" in message
    # the message lists every name a knob may name
    assert str(list(KNOB_ICONS)) in message
    assert "KNOB_ICONS" in message


def test_the_icon_of_a_knob_round_trips_and_a_knob_without_one_leaves_it_out(
    panel: Panel,
) -> None:
    """A knob with an icon carries it in `panel/2`; a knob without one has no key."""
    egfr, dose, *rest = panel.knobs
    iconed = panel.model_copy(
        update={"knobs": (egfr.model_copy(update={"icon": "kidney"}), dose, *rest)}
    )
    payload = panel_payload(iconed)
    assert payload["axes"][0]["icon"] == "kidney"
    assert all("icon" not in axis for axis in payload["axes"][1:])
    assert panel_from_payload(payload) == iconed
    assert panel_from_payload(payload).knobs[0].icon == "kidney"
    # a declaration without icons is the payload it was, without the key
    assert all("icon" not in axis for axis in panel_payload(panel)["axes"])
    # the reader of the payload is strict: an icon no knob names is refused
    payload["axes"][0]["icon"] = "lung"
    with pytest.raises(ValidationError, match="names the icon 'lung'"):
        panel_from_payload(payload)


def test_the_bands_are_a_field_of_the_payload(panel: Panel, minimal: Panel) -> None:
    """Every field is dumped: a panel without bands has an empty list of them."""
    band = PanelBand(low=5.0, high=15.0, label="Therapeutic range")
    linear = minimal.model_copy(update={"bands": (band,)})
    assert panel_payload(linear)["bands"] == [
        {"low": 5.0, "high": 15.0, "label": "Therapeutic range"}
    ]
    assert panel_from_payload(panel_payload(linear)) == linear
    assert panel_payload(minimal)["bands"] == []
    assert panel_from_payload(panel_payload(panel)).bands == panel.bands


@pytest.mark.parametrize(
    ("band", "why"),
    [
        ({"low": 2.0, "high": 1.0, "label": "range"}, "needs low < high"),
        ({"low": 1.0, "high": 1.0, "label": "range"}, "needs low < high"),
        ({"low": 0.0, "high": float("inf"), "label": "range"}, "finite"),
        ({"low": float("nan"), "high": 1.0, "label": "range"}, "finite"),
        ({"low": 0.0, "high": 1.0, "label": " "}, "not empty"),
        ({"low": 0.0, "high": 1.0}, "label"),
    ],
)
def test_a_band_is_a_range_of_finite_values_with_a_label(
    band: dict[str, Any], why: str
) -> None:
    with pytest.raises(ValidationError, match=why):
        PanelBand.model_validate(band)


def test_the_bands_of_a_panel_are_bounded_and_need_curves_and_a_positive_log_axis(
    panel: Panel, minimal: Panel
) -> None:
    band = PanelBand(low=1.0, high=2.0, label="range")
    with pytest.raises(ValidationError, match=f"at most {MAX_BANDS}"):
        Panel.model_validate(
            {**minimal.model_dump(), "bands": [band.model_dump()] * (MAX_BANDS + 1)}
        )
    Panel.model_validate(
        {**minimal.model_dump(), "bands": [band.model_dump()] * MAX_BANDS}
    )
    with pytest.raises(ValidationError, match="declares bands of its value axis"):
        Panel.model_validate(
            {**minimal.model_dump(), "curves": [], "bands": [band.model_dump()]}
        )
    # a band lies within a declared limit of the value axis
    for limits in ({"y_max": 1.5}, {"y_min": 1.5}):
        with pytest.raises(ValidationError, match="lies outside its value axis"):
            Panel.model_validate(
                {**minimal.model_dump(), **limits, "bands": [band.model_dump()]}
            )
    Panel.model_validate(
        {
            **minimal.model_dump(),
            "y_min": 1.0,
            "y_max": 2.0,
            "bands": [band.model_dump()],
        }
    )
    # the curves of the panel declare the log scale
    with pytest.raises(ValidationError, match="not positive"):
        Panel.model_validate(
            {
                **panel.model_dump(),
                "bands": [{"low": 0.0, "high": 1.0, "label": "range"}],
            }
        )


def test_a_payload_of_the_declared_keys_only_is_read(minimal: Panel) -> None:
    """The reader of the annotation builds its payload itself (Task 2)."""
    assert (
        panel_from_payload(
            {
                "contract": CONTRACT,
                "panel": {"id": "decay", "title": "decay"},
                "curves": [{"id": "[S1]", "label": "S1"}],
                "simulation": {"end": 10.0},
            }
        )
        == minimal
    )


def test_a_panel_is_picklable(panel: Panel) -> None:
    assert pickle.loads(pickle.dumps(panel)) == panel


def test_the_payload_names_the_knobs_as_the_axes_of_the_grid(panel: Panel) -> None:
    payload = panel_payload(panel)
    assert [axis["id"] for axis in payload["axes"]] == ["egfr", "dose", "a1", "a2"]
    assert payload["panel"] == {
        "id": "renal",
        "title": panel.title,
        "subtitle": panel.subtitle,
        "x_label": panel.x_label,
        "y_label": panel.y_label,
        "y_min": 0.001,
        "y_max": 1.0,
        "x_max": 24.0,
        # the panel states no pharmacokinetic parameters, which a renderer
        # reads as a table it does not draw
        "pk": False,
    }


def test_the_payload_carries_the_limits_of_a_request(panel: Panel) -> None:
    assert panel_payload(panel)["limits"] == {
        "end": MAX_END,
        "points": MAX_POINTS,
        "knobs": MAX_KNOBS,
        "grid": MAX_GRID,
        "curves": MAX_CURVES,
    }


def test_a_payload_of_another_contract_version_is_refused() -> None:
    with pytest.raises(ContractError, match="panel/1"):
        panel_from_payload({"contract": "panel/1", "panel": {}})


def test_a_payload_without_a_contract_is_refused() -> None:
    with pytest.raises(ContractError):
        panel_from_payload({"panel": {}})


def test_an_unknown_field_of_a_payload_is_refused(panel: Panel) -> None:
    payload = panel_payload(panel)
    payload["axes"][0]["unknown"] = 1
    with pytest.raises(ValidationError, match="unknown"):
        panel_from_payload(payload)


def test_the_payload_is_json_and_carries_no_python_type(panel: Panel) -> None:
    payload = panel_payload(panel)
    assert json.loads(json.dumps(payload)) == payload
    for value in _leaves(payload):
        assert value is None or isinstance(value, (str, int, float, bool)), value


def _leaves(value: Any) -> list[Any]:
    if isinstance(value, dict):
        assert all(isinstance(key, str) for key in value)
        return [leaf for item in value.values() for leaf in _leaves(item)]
    if isinstance(value, list):
        return [leaf for item in value for leaf in _leaves(item)]
    return [value]


def test_the_contract_of_an_app_is_its_version() -> None:
    assert APP_CONTRACT == "app/1"


def test_the_app_payload_round_trips(app: App) -> None:
    payload = app_payload(app)
    assert payload["contract"] == "app/1"
    assert [page["id"] for page in payload["pages"]] == ["renal", "pk"]
    assert [page["panels"] for page in payload["pages"]] == [
        ["renal", "tubular"],
        ["pk"],
    ]
    assert [variant["label"] for variant in payload["variants"]] == [
        "healthy",
        "renal impairment",
    ]
    assert payload["licenses"] == ["CC BY-SA 4.0", "MIT"]
    assert payload["pages"][0]["scenarios"] == [
        {"id": "healthy", "label": "healthy, 25 mg", "values": {"dose": 25.0}},
        {
            "id": "severe",
            "label": "severe impairment, 12.5 mg",
            "values": {"egfr": 0.2, "dose": 12.5},
        },
    ]
    assert payload["pages"][1]["scenarios"] == []
    assert app_from_payload(payload) == app


@pytest.mark.parametrize(
    ("scenario", "match"),
    [
        ({"id": "1st", "label": "x", "values": {"dose": 1.0}}, "'1st' .* no SId"),
        ({"id": "s", "label": " ", "values": {"dose": 1.0}}, "needs its label"),
        ({"id": "s", "label": "x", "values": {}}, "sets no knob"),
        ({"id": "s", "label": "x", "values": {"dose": float("nan")}}, "finite"),
    ],
)
def test_a_scenario_which_is_no_state_of_knobs_is_refused(
    scenario: dict[str, Any], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        Scenario.model_validate(scenario)


def test_two_scenarios_of_one_id_on_a_page_are_refused() -> None:
    one = Scenario(id="healthy", label="healthy", values={"dose": 25.0})
    with pytest.raises(ValidationError, match=r"scenarios \['healthy'\] twice"):
        AppPage(id="renal", title="Renal", panels=("renal",), scenarios=(one, one))
    # the same id on two pages is two scenarios
    App(
        title="t",
        pages=(
            AppPage(id="a", title="A", panels=("renal",), scenarios=(one,)),
            AppPage(id="b", title="B", panels=("renal",), scenarios=(one,)),
        ),
    )


def test_the_app_payload_round_trips_a_minimal_app() -> None:
    """An app of the required fields only, so the defaults round trip too."""
    minimal = App(
        title="decay",
        pages=(AppPage(id="decay", title="decay", panels=("decay",)),),
    )
    assert (minimal.subtitle, minimal.citation, minimal.doi) == ("", "", None)
    assert (minimal.variants, minimal.licenses) == ((), ())
    assert app_from_payload(app_payload(minimal)) == minimal


@pytest.mark.parametrize("doi", [None, "", "  "])
def test_an_app_without_a_doi_has_none_and_its_payload_an_empty_text(
    doi: str | None,
) -> None:
    """An app passes on the DOI of release settings without one: no DOI line."""
    app = App(
        title="decay",
        pages=(AppPage(id="decay", title="decay", panels=("decay",)),),
        doi=doi,
    )
    assert app.doi is None
    # the shell shows a DOI line for a text which is not empty only
    assert app_payload(app)["doi"] == ""
    assert app_from_payload(app_payload(app)) == app


def test_the_app_payload_is_json_and_carries_no_python_type(app: App) -> None:
    payload = app_payload(app)
    assert json.loads(json.dumps(payload)) == payload
    for value in _leaves(payload):
        assert value is None or isinstance(value, (str, int, float, bool)), value


def test_an_app_payload_of_another_contract_version_is_refused() -> None:
    with pytest.raises(ContractError, match="app/2"):
        app_from_payload({"contract": "app/2", "title": "decay", "pages": []})
    with pytest.raises(ContractError):
        app_from_payload({"title": "decay", "pages": []})


def test_an_unknown_field_of_an_app_payload_is_refused(app: App) -> None:
    payload = app_payload(app)
    payload["pages"][0]["unknown"] = 1
    with pytest.raises(ValidationError, match="unknown"):
        app_from_payload(payload)


def test_an_app_without_a_page_is_refused() -> None:
    with pytest.raises(ValidationError):
        App(title="decay", pages=())


def test_a_page_without_a_panel_is_refused() -> None:
    with pytest.raises(ValidationError, match="panel"):
        App(title="decay", pages=(AppPage(id="decay", title="decay", panels=()),))


def test_a_page_which_lists_one_panel_twice_is_refused() -> None:
    with pytest.raises(ValidationError, match="renal"):
        AppPage(id="kidney", title="Kidney", panels=("renal", "pk", "renal"))


def test_two_pages_of_one_id_are_refused() -> None:
    page = AppPage(id="renal", title="Renal impairment", panels=("renal",))
    with pytest.raises(ValidationError, match="renal"):
        App(title="hctz", pages=(page, page))


def test_two_variants_of_one_id_are_refused() -> None:
    variant = AppVariant(id="default", label="healthy")
    with pytest.raises(ValidationError, match="default"):
        App(
            title="hctz",
            pages=(AppPage(id="renal", title="Renal", panels=("renal",)),),
            variants=(variant, variant),
        )


@pytest.mark.parametrize(
    "id_",
    ["", "1page", "renal pk", "renal/pk", "../pk", "renal.pk", "renal-pk"],
)
def test_an_id_of_a_page_or_a_variant_which_is_no_sid_is_refused(id_: str) -> None:
    """The id of a page is the one a link of the app names, so it is no path."""
    with pytest.raises(ValidationError, match="SId"):
        AppPage(id=id_, title="Renal impairment", panels=("renal",))
    with pytest.raises(ValidationError, match="SId"):
        AppVariant(id=id_, label="healthy")


@pytest.mark.parametrize(
    "build",
    [
        lambda: App(
            title="  ",
            pages=(AppPage(id="renal", title="Renal", panels=("renal",)),),
        ),
        lambda: AppPage(id="renal", title="", panels=("renal",)),
        lambda: AppVariant(id="default", label=""),
    ],
)
def test_a_title_which_is_empty_is_refused(build: Callable[[], Any]) -> None:
    """A title and a label are shown, so they are no empty text."""
    with pytest.raises(ValidationError):
        build()


def test_an_app_is_frozen_and_forbids_unknown_fields(app: App) -> None:
    with pytest.raises(ValidationError):
        app.title = "another title"
    with pytest.raises(ValidationError, match="footer"):
        App(
            title="hctz",
            pages=(AppPage(id="renal", title="Renal", panels=("renal",)),),
            footer="a footer",
        )


def test_an_app_is_picklable(app: App) -> None:
    assert pickle.loads(pickle.dumps(app)) == app


def test_the_module_imports_pydantic_and_the_standard_library_only() -> None:
    """`sbmlsim.project` imports it, so it imports no simulator and no libsbml.

    At its module level it imports the distributions of a population and their
    reserved symbols, which import pydantic and the standard library only. The
    other modules of sbmlsim it imports are imported inside the functions which
    need them: `sbmlsim.engine`, which imports the standard library only, in
    the check of the name of a colour map, which reads the maps of the renderer
    from the bindings (`ColorScaleSpec`), and the compiler of a population and
    the parser of the formulas of its scalars (`PopulationPanel.compiled`,
    `PopulationPanel.selections`), the compiler also under `TYPE_CHECKING`.
    """
    path = Path(__file__).parents[1] / "src" / "sbmlsim" / "panel.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    imported = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            imported.add((node.module or "").split(".")[0])
    module_level = {
        node.module
        for node in tree.body
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("sbmlsim")
    }
    assert imported <= {*sys.stdlib_module_names, "__future__", "pydantic", "sbmlsim"}
    sbmlsim_modules = {
        node.module
        for node in ast.walk(tree)
        if isinstance(node, ast.ImportFrom)
        and (node.module or "").startswith("sbmlsim")
    }
    assert module_level == {
        "sbmlsim.panel_drawing",
        "sbmlsim.population.distributions",
        "sbmlsim.population.symbols",
    }
    assert sbmlsim_modules == {
        *module_level,
        "sbmlsim.engine",
        "sbmlsim.population.compiler",
        "sbmlsim.simulator.formula",
    }
    code = (
        "import sys, sbmlsim.panel; print(sorted(m for m in ('sbmlsim_core', "
        "'sbmlsim.population.compiler', 'sbmlsim.simulator.formula') "
        "if m in sys.modules))"
    )
    loaded = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert loaded.stdout.strip() == "[]"


def test_a_project_declares_the_panels_of_a_model_without_an_annotation(
    tmp_path: Path, panel: Panel
) -> None:
    from sbmlsim.project import Project

    project = Project(name="toy", root=tmp_path, panels={panel.id: panel})
    assert project.panels == {"renal": panel}
    assert Project(name="toy", root=tmp_path).panels == {}


def test_a_project_declares_the_app_of_its_model(tmp_path: Path, app: App) -> None:
    """The pages of the app are the project's, they are no model semantics."""
    from sbmlsim.project import Project

    project = Project(name="toy", root=tmp_path, app=app)
    assert project.app == app
    assert Project(name="toy", root=tmp_path).app is None
    with pytest.raises(ValidationError):
        Project(name="toy", root=tmp_path, app="an app")


#: the parts of a declaration, each with every required text set, which the
#: tests of the empty texts and the numbers which are not finite vary
_PARTS: dict[str, tuple[type, dict[str, Any]]] = {
    "choice": (Choice, {"label": "12.5 mg", "value": 12.5}),
    "knob": (
        Knob,
        {"id": "dose", "label": "dose", "min": 1.0, "max": 2.0, "default": 1.0},
    ),
    "curve": (PanelCurve, {"id": "[S1]", "label": "S1"}),
    "data": (
        PanelData,
        {"id": "s", "label": "a study", "dataset": "Study_Fig1", "x": "t", "y": "y"},
    ),
    "simulation": (PanelSimulation, {"end": 10.0}),
    "panel": (
        Panel,
        {"id": "p", "title": "a panel", "curves": (), "simulation": {"end": 10.0}},
    ),
}


@pytest.mark.parametrize(
    ("part", "field"),
    [
        ("choice", "label"),
        ("knob", "id"),
        ("knob", "label"),
        ("knob", "target"),
        ("knob", "unit"),
        ("curve", "id"),
        ("curve", "label"),
        ("curve", "unit"),
        ("data", "id"),
        ("data", "label"),
        ("data", "curve"),
        ("data", "x"),
        ("data", "y"),
        ("data", "yerr"),
        ("data", "conversion"),
        ("data", "unit"),
        ("simulation", "variant"),
        ("simulation", "x_unit"),
        ("panel", "id"),
        ("panel", "title"),
        ("panel", "x_label"),
    ],
)
@pytest.mark.parametrize("text", ["", "  "])
def test_an_empty_text_of_a_declaration_is_refused(
    part: str, field: str, text: str
) -> None:
    """An empty text is no attribute of the annotation, which drops the panel."""
    cls, fields = _PARTS[part]
    cls(**fields)
    with pytest.raises(ValidationError, match="not empty"):
        cls(**{**fields, field: text})


def test_the_texts_which_may_be_empty_are_the_ones_whose_default_is() -> None:
    """The subtitle and the label of the value axis read back empty as they are."""
    cls, fields = _PARTS["panel"]
    panel = cls(**{**fields, "subtitle": "", "y_label": ""})
    assert (panel.subtitle, panel.y_label) == ("", "")


@pytest.mark.parametrize("value", [math.inf, -math.inf, math.nan])
@pytest.mark.parametrize(
    ("part", "field"),
    [
        ("choice", "value"),
        ("knob", "min"),
        ("knob", "max"),
        ("knob", "default"),
    ],
)
def test_a_number_which_is_not_finite_is_refused(
    part: str, field: str, value: float
) -> None:
    """A bound of infinity has a grid of infinities, which is no JSON."""
    cls, fields = _PARTS[part]
    with pytest.raises(ValidationError, match="finite"):
        cls(**{**fields, field: value})


@pytest.mark.parametrize("value", [math.inf, math.nan])
def test_a_value_of_the_preinitialization_or_a_state_which_is_not_finite_is_refused(
    value: float,
) -> None:
    with pytest.raises(ValidationError, match="finite"):
        PanelSimulation(end=10.0, preinit={"BW": value})
    with pytest.raises(ValidationError, match="finite"):
        PanelData(
            id="s",
            label="a study",
            dataset="Study_Fig1",
            x="t",
            y="y",
            at={"dose": value},
        )


def test_an_app_carries_a_figure_through_its_payload(app: App) -> None:
    figure = AppFigure(
        svg="<svg/>", title="The model", panels={"li/sub:gli": ("renal",)}
    )
    carried = app.model_copy(update={"figure": figure})
    payload = app_payload(carried)
    assert payload["figure"]["panels"] == {"li/sub:gli": ["renal"]}
    assert app_from_payload(json.loads(json.dumps(payload))) == carried


def test_an_app_without_a_figure_reads_as_it_did(app: App) -> None:
    payload = app_payload(app)
    assert payload["figure"] is None
    assert app_from_payload(payload) == app


def test_a_page_shows_the_panels_it_lists() -> None:
    with pytest.raises(ValidationError, match="shown"):
        AppPage(id="p", title="P", panels=("a",), shown=("b",))
    with pytest.raises(ValidationError, match="without `figure`"):
        AppPage(id="p", title="P", panels=("a",), shown=("a",))
    with pytest.raises(ValidationError, match="twice"):
        AppPage(id="p", title="P", panels=("a",), figure=True, shown=("a", "a"))
    page = AppPage(id="p", title="P", panels=("a", "b"), figure=True, shown=("b",))
    assert page.figure and page.shown == ("b",)


def test_a_figure_selects_panels_the_app_has(app: App) -> None:
    figure = AppFigure(svg="<svg/>", title="T", panels={"li": ("nope",)})
    with pytest.raises(ValidationError, match="no page of the app lists"):
        App.model_validate({**app.model_dump(), "figure": figure.model_dump()})


def test_an_inline_figure_is_bounded() -> None:
    with pytest.raises(ValidationError, match="512"):
        AppFigure(svg="<svg>" + "x" * (512 * 1024), title="T", panels={})


def test_the_figure_limit_is_inclusive() -> None:
    head = "<svg>"
    AppFigure(svg=head + "x" * (MAX_FIGURE_BYTES - len(head) - 1), title="T", panels={})
    AppFigure(svg=head + "x" * (MAX_FIGURE_BYTES - len(head)), title="T", panels={})
    with pytest.raises(ValidationError, match="512"):
        AppFigure(
            svg=head + "x" * (MAX_FIGURE_BYTES - len(head) + 1), title="T", panels={}
        )


def test_a_figure_selects_a_panel_once() -> None:
    with pytest.raises(ValidationError, match="twice"):
        AppFigure(svg="<svg/>", title="T", panels={"li": ("a", "a")})


def test_a_page_shows_a_figure_the_app_has(app: App) -> None:
    page = AppPage(id="p", title="P", panels=("a",), figure=True)
    with pytest.raises(ValidationError, match="does not declare"):
        App(title="T", pages=(page,))
    figure = AppFigure(svg="<svg/>", title="T", panels={})
    assert App(title="T", pages=(page,), figure=figure).figure == figure
    unused = AppPage(id="q", title="Q", panels=("a",))
    assert App(title="T", pages=(unused,), figure=figure).figure == figure


@pytest.mark.parametrize("svg", ["", "   ", "\n\t "], ids=["empty", "spaces", "blank"])
def test_a_figure_which_draws_nothing_is_refused(svg: str) -> None:
    with pytest.raises(ValidationError, match="svg"):
        AppFigure(svg=svg, title="T", panels={})
    AppFigure(svg="<svg/>", title="T", panels={})


# ----------------------------------------------------------------------------
# the scenarios of a variant (#524)
# ----------------------------------------------------------------------------
def _variant_app() -> App:
    """Get an app of one page whose second variant declares its own scenarios."""
    return App(
        title="t",
        pages=(
            AppPage(
                id="renal",
                title="Renal",
                panels=("renal",),
                scenarios=(
                    Scenario(id="normal", label="normal", values={"dose": 25.0}),
                ),
            ),
            AppPage(id="dose", title="Dose", panels=("dose",)),
        ),
        variants=(
            AppVariant(id="female", label="female"),
            AppVariant(
                id="male",
                label="male",
                scenarios={
                    "renal": (
                        Scenario(id="study", label="study", values={"dose": 12.5}),
                    )
                },
            ),
        ),
    )


def test_a_variant_declares_the_scenarios_of_a_page_of_its_own() -> None:
    """A build whose knobs offer other stops offers its own scenarios (#524)."""
    app = _variant_app()

    assert [one.id for one in app.scenarios_of("male")["renal"]] == ["study"]
    # the page keeps its own in a variant which declares none, on a page the
    # variant does not name, and for a variant the app does not have
    assert [one.id for one in app.scenarios_of("female")["renal"]] == ["normal"]
    assert app.scenarios_of("male")["dose"] == ()
    assert [one.id for one in app.scenarios_of("nope")["renal"]] == ["normal"]
    assert [one.id for one in app.scenarios_of()["renal"]] == ["normal"]
    # every page of the app, in its order
    assert list(app.scenarios_of("male")) == ["renal", "dose"]


def test_the_scenarios_of_a_variant_are_part_of_the_contract() -> None:
    """The payload carries them, so a round trip keeps them (#524)."""
    app = _variant_app()

    payload = app_payload(app)

    assert payload["variants"][1]["scenarios"] == {
        "renal": [{"id": "study", "label": "study", "values": {"dose": 12.5}}]
    }
    assert payload["variants"][0]["scenarios"] == {}
    assert app_from_payload(payload) == app


def test_a_variant_which_names_a_page_the_app_has_not_is_refused() -> None:
    one = Scenario(id="s", label="s", values={"dose": 1.0})
    with pytest.raises(ValidationError, match=r"pages \['nope'\]"):
        App(
            title="t",
            pages=(AppPage(id="renal", title="Renal", panels=("renal",)),),
            variants=(AppVariant(id="male", label="male", scenarios={"nope": (one,)}),),
        )


def test_two_scenarios_of_one_id_in_a_variant_are_refused() -> None:
    one = Scenario(id="s", label="s", values={"dose": 1.0})
    with pytest.raises(ValidationError, match=r"scenarios \['s'\] of the page"):
        App(
            title="t",
            pages=(AppPage(id="renal", title="Renal", panels=("renal",)),),
            variants=(
                AppVariant(id="male", label="male", scenarios={"renal": (one, one)}),
            ),
        )


# ----------------------------------------------------------------------------
# map panels, knob regions and live figures
# ----------------------------------------------------------------------------
def _triangle(dx: float) -> tuple[tuple[tuple[float, float], ...], ...]:
    """The rings of a polygon of one triangle, moved by `dx`."""
    return (((dx, 0.0), (dx + 1.0, 0.0), (dx + 1.0, 1.0)),)


def _map(**changes: Any) -> Any:
    """A map of two zones and two readouts, of the fields of `changes`."""
    from sbmlsim.panel import ColorScaleSpec, MapGeometry, MapMark, MapPanel, MapReadout

    fields: dict[str, Any] = {
        "id": "lobule",
        "title": "Lobule",
        "subtitle": "Where does the oxygen run out?",
        "geometry": MapGeometry(
            rings=(_triangle(0.0), _triangle(2.0)),
            ids=("z1", "z2"),
            outline=(((0.0, 0.0), (3.0, 0.0), (3.0, 1.0)),),
            marks=(MapMark(x=0.5, y=0.5, label="portal triad"),),
        ),
        "readouts": (
            MapReadout(
                id="o2", label="oxygen", unit="mM", targets=("[O2_z1]", "[O2_z2]")
            ),
            MapReadout(
                id="atp",
                label="ATP",
                unit="mM",
                targets=("[ATP_z1]", "[ATP_z2]"),
                scale=ColorScaleSpec(
                    stops=((0.0, "#000000"), (1.0, "#ffffff")), high=2.0
                ),
            ),
        ),
        "knobs": (EGFR,),
        "simulation": PanelSimulation(end=120.0, points=60, x_unit="hr"),
        "time": 1.0,
        "curves_of_zone": (PanelCurve(id="{target}", label="{readout}, {zone}"),),
    }
    fields.update(changes)
    return MapPanel(**fields)


def test_a_map_panel_round_trips_through_its_payload() -> None:
    from sbmlsim.panel import MAP_CONTRACT, map_from_payload, map_payload

    lobule = _map()
    payload = map_payload(lobule)
    assert payload["contract"] == MAP_CONTRACT
    assert set(payload) == {
        "contract",
        "map",
        "geometry",
        "readouts",
        "axes",
        "simulation",
        "curves_of_zone",
        "limits",
    }
    # plain JSON, which reads back as the map it was written of
    text = json.dumps(payload, allow_nan=False)
    assert map_from_payload(json.loads(text)) == lobule
    assert pickle.loads(pickle.dumps(lobule)) == lobule
    # the scale of a readout is the `ColorScale` of `figure/1`, the default
    # map viridis where the readout declares none
    scale = payload["readouts"][1]["scale"]
    assert scale["stops"] == [[0.0, "#000000"], [1.0, "#ffffff"]]
    assert scale["name"] is None
    assert payload["readouts"][0]["scale"] is None
    with pytest.raises(ContractError, match="panel/1"):
        map_from_payload({**payload, "contract": "panel/1"})


def test_a_map_runs_as_the_panel_of_its_targets_and_zones() -> None:
    lobule = _map()
    run = lobule.run_panel()
    assert isinstance(run, Panel)
    assert run.id == lobule.id
    assert run.knobs == lobule.knobs
    assert run.simulation == lobule.simulation
    # the targets of the readouts, then the curves of the zones, each once
    assert [curve.id for curve in run.curves] == [
        "[O2_z1]",
        "[O2_z2]",
        "[ATP_z1]",
        "[ATP_z2]",
    ]
    assert lobule.zone_curves("z2") == (
        PanelCurve(id="[O2_z2]", label="oxygen, z2", unit="mM"),
        PanelCurve(id="[ATP_z2]", label="ATP, z2", unit="mM"),
    )
    with pytest.raises(KeyError, match="'z3' is no polygon"):
        lobule.zone_curves("z3")


def test_a_map_readout_needs_one_target_per_polygon() -> None:
    from sbmlsim.panel import MapReadout

    wrong = MapReadout(id="o2", label="oxygen", targets=("[O2_z1]",))
    with pytest.raises(ValidationError, match="'o2' of the map panel 'lobule' has 1"):
        _map(readouts=(wrong,))
    with pytest.raises(ValidationError, match=re.escape("has no '{target}'")):
        _map(curves_of_zone=(PanelCurve(id="[O2]", label="oxygen"),))
    with pytest.raises(ValidationError, match="2 ids for 1 polygons"):
        from sbmlsim.panel import MapGeometry

        MapGeometry(rings=(_triangle(0.0),), ids=("z1", "z2"))
    with pytest.raises(ValidationError, match="'\\[O2_z1\\]' in the units"):
        _map(curves_of_zone=(PanelCurve(id="{target}", label="x", unit="uM"),))


def test_a_colour_scale_draws_polygons_through_the_plot_api() -> None:
    from sbmlsim.panel import ColorScaleSpec
    from sbmlsim.plot import Chart

    scale = ColorScaleSpec(name="magma", low=0.0, high=2.0)
    assert scale.arguments() == {
        "scale": "magma",
        "log": False,
        "start": 0.0,
        "end": 1.0,
        "low": 0.0,
        "high": 2.0,
    }
    lobule = _map()
    chart = Chart()
    chart.plot().polygons(
        [[list(ring) for ring in rings] for rings in lobule.geometry.rings],
        [0.5, math.nan],
        ids=list(lobule.geometry.ids),
        **scale.arguments(),
    )
    (element,) = chart.spec()["plots"][0]["elements"]
    assert element["kind"] == "polygons"
    assert element["polygon_ids"] == ["z1", "z2"]
    assert element["values"] == [0.5, None]
    assert element["scale"] == {
        "name": "magma",
        "low": 0.0,
        "high": 2.0,
        "log": False,
    }
    with pytest.raises(ValidationError, match="the map 'magma' or stops"):
        ColorScaleSpec(name="magma", stops=((0.0, "#000000"), (1.0, "#ffffff")))
    with pytest.raises(ValidationError, match="low <= high"):
        ColorScaleSpec(low=2.0, high=1.0)


def test_a_colour_scale_takes_the_colour_maps_of_the_renderer() -> None:
    """Every map the renderer of sbmlsim-core draws is a name of a scale."""
    from sbmlsim.engine import import_core
    from sbmlsim.panel import ColorScaleSpec

    names = import_core().COLOR_SCALES
    assert "blues" in names
    for name in names:
        assert ColorScaleSpec(name=name).name == name


@pytest.mark.parametrize("name", ["Blues", "VIRIDIS", "jet", "no map"])
def test_a_colour_scale_of_a_map_the_renderer_has_not_is_refused(name: str) -> None:
    """A map the renderer does not draw would leave the map of a page blank."""
    from sbmlsim.panel import ColorScaleSpec

    with pytest.raises(ValidationError) as error:
        ColorScaleSpec(name=name)
    message = str(error.value)
    assert f"'{name}'" in message
    assert "'viridis'" in message
    assert "'rdbu'" in message
    assert "'rdbu_r'" not in message
    assert "'<name>_r'" in message
    suggested = f"Did you mean '{name.lower()}'"
    assert (suggested in message) == (name in ("Blues", "VIRIDIS"))


def test_a_map_readout_of_a_colour_map_the_renderer_has_not_is_refused() -> None:
    """`Blues` of matplotlib is `blues` of the renderer, no other case is one."""
    from sbmlsim.panel import ColorScaleSpec, MapReadout, map_from_payload, map_payload

    with pytest.raises(ValidationError, match=r"'Blues'.*'blues'"):
        MapReadout(
            id="o2",
            label="oxygen",
            targets=("[O2_z1]", "[O2_z2]"),
            scale=ColorScaleSpec(name="Blues"),
        )
    payload = map_payload(_map())
    payload["readouts"][0]["scale"] = {"name": "Blues"}
    with pytest.raises(ValidationError, match="'Blues'"):
        map_from_payload(payload)


def test_a_simulation_of_a_panel_has_changes_and_a_start() -> None:
    from sbmlsim.panel import PanelChange

    simulation = PanelSimulation(
        start=-10.0,
        end=60.0,
        changes=(PanelChange(time=30.0, target="[S]", value=1.5),),
    )
    assert simulation.model_dump(mode="json")["changes"] == [
        {"time": 30.0, "target": "[S]", "value": 1.5, "formula": None, "at": None}
    ]
    with pytest.raises(ValidationError, match="outside of the simulation"):
        PanelSimulation(
            end=60.0, changes=(PanelChange(time=90.0, target="S", value=1),)
        )
    with pytest.raises(ValidationError, match="twice at the time"):
        PanelSimulation(
            end=60.0,
            changes=(
                PanelChange(time=1.0, target="S", value=1),
                PanelChange(time=1.0, target="S", value=2),
            ),
        )
    with pytest.raises(ValidationError, match="start < end"):
        PanelSimulation(start=60.0, end=60.0)
    with pytest.raises(ValidationError, match="needs its times"):
        PanelSimulation(end=1.0, output="times")
    with pytest.raises(ValidationError, match="ascending"):
        PanelSimulation(end=2.0, output="times", times=(1.0, 0.5))
    # every field is dumped, also at its default
    dumped = PanelSimulation(end=1.0).model_dump(mode="json")
    assert {k: dumped[k] for k in ("start", "changes", "output", "times")} == {
        "start": 0.0,
        "changes": [],
        "output": "grid",
        "times": [],
    }
    assert simulation.model_dump(mode="json")["start"] == -10.0


def test_a_knob_region_names_only_knobs_of_the_app() -> None:
    figure = AppFigure(
        svg="<svg><g data-k='pump'/></svg>",
        title="circuit",
        panels={},
        knobs={"pump": ("egfr",)},
        values={"pump": "egfr"},
    )
    app = App(
        title="t",
        pages=(
            AppPage(id="setup", title="setup", panels=("renal",), figure=True),
            AppPage(id="other", title="other", panels=("dose",)),
        ),
        figure=figure,
    )
    assert figure.region_knobs() == {"egfr"}
    assert app_from_payload(app_payload(app)) == app
    # a knob of the page which shows the figure, whatever the other pages have
    app.check_figure_knobs({"setup": {"egfr", "dose"}, "other": set()})
    with pytest.raises(ValueError, match=r"region 'pump' .* knob 'egfr'.*'setup'"):
        app.check_figure_knobs({"setup": {"dose"}, "other": {"egfr"}})
    with pytest.raises(ValidationError, match="opens the knobs \\['egfr'\\] twice"):
        AppFigure(svg="<svg/>", title="t", panels={}, knobs={"pump": ("egfr", "egfr")})
    with pytest.raises(ValidationError, match="opens no knob"):
        AppFigure(svg="<svg/>", title="t", panels={}, knobs={"pump": ()})


def _lobule_experiment() -> Any:
    """The experiment of the live figure of the lobule demo, initialized and run."""
    from examples.panels.lobule import LobuleFlow
    from sbmlsim.experiment import ExperimentRunner
    from sbmlsim.simulator import Simulator

    runner = ExperimentRunner(
        [LobuleFlow], simulator=Simulator(), base_path=Path("."), data_path=Path(".")
    )
    experiment = runner.experiments["LobuleFlow"]
    experiment.run(runner.simulator)
    return experiment


def test_a_live_figure_binds_every_curve_of_an_experiment_figure() -> None:
    from examples.panels.lobule import O2_IN
    from sbmlsim.live import live_figures
    from sbmlsim.panel import LIVE_CONTRACT, live_from_payload, live_payload

    experiment = _lobule_experiment()
    static = experiment.create_figures()["flow"].spec()
    live = live_figures(experiment, knobs=[O2_IN])["flow"]
    elements = {
        element["id"]: element
        for plot in static["plots"]
        for element in plot["elements"]
    }
    bound = {binding.element: binding for binding in live.bindings}
    # the spec of the live figure is the spec of the static figure, without
    # the curves of the run of the experiment in its bound elements, which a
    # page fills from its own runs: nothing of it is precomputed
    blanked = json.loads(json.dumps(static))
    for plot in blanked["plots"]:
        for element in plot["elements"]:
            if element["id"] in bound:
                assert element["x"] and element["y"]
                element["x"], element["y"] = [], []
    assert live.spec == blanked
    # every curve of a simulation, one per point of the scan of the flow in
    # each of the two plots, and the study data stays as it is drawn
    assert len(bound) == 6
    unbound = set(elements) - set(bound)
    assert {elements[one].get("label") for one in unbound} == {"study"}
    assert sorted(live.simulations) == [
        "task_flows[0]",
        "task_flows[1]",
        "task_flows[2]",
    ]
    assert {binding.y for binding in bound.values()} == {"[O2_z1]", "[O2_z20]"}
    assert {binding.unit for binding in bound.values()} == {"micromole / liter"}
    # a point of the scan is its value of the flow in the unit of the model,
    # l/min, over the pre-initialization of the plan, from 0 to 2 h in min
    flows = [live.simulations[f"task_flows[{k}]"] for k in range(3)]
    assert [simulation.preinit["Q"] for simulation in flows] == pytest.approx(
        [0.5e-3, 1e-3, 2e-3]
    )
    # the output of the experiment, the steps of the integrator, so the live
    # figure at the defaults of its knobs draws the curves of the static one;
    # its axis is in the time unit of the model, minutes, which is delivered
    # as it is (`x_unit=None`)
    assert {(s.start, s.end, s.output, s.x_unit) for s in flows} == {
        (0.0, 120.0, "steps", None)
    }
    assert {(c.time, c.target) for s in flows for c in s.changes} == {(60.0, "vmax")}
    # a grid of output times is an opt-in
    grid = live_figures(experiment, knobs=[O2_IN], points=100)["flow"]
    assert {(s.output, s.points) for s in grid.simulations.values()} == {("grid", 100)}
    assert live_from_payload(json.loads(json.dumps(live_payload(live)))) == live
    assert live_payload(live)["contract"] == LIVE_CONTRACT
    run = live.run_panel("task_flows[1]")
    # the selections in the units of the model, which the bindings convert
    assert [(curve.id, curve.unit) for curve in run.curves] == [
        ("[O2_z1]", None),
        ("[O2_z20]", None),
    ]
    assert run.knobs == (O2_IN,)


def test_a_live_figure_draws_the_rules_entries_and_caps_of_the_static_one() -> None:
    """A rule, a legend entry alone and the caps of error bars draw no data.

    They are the elements of the static figure in the live one, unbound, so
    the live figure at the defaults of its knobs is the static figure.
    """
    from examples.panels.lobule import O2_IN
    from sbmlsim.live import live_figures
    from sbmlsim.plot.resolve import figure_chart

    experiment = _lobule_experiment()
    figure = experiment._figures["flow"]
    first = figure.plots[0]
    # the change of the uptake at 60 min in every plot and the key of the
    # study data in the first, which has none
    figure.rule(1, unit="hr", label="uptake doubles", color="gray", linestyle=":")
    first.legend_entry("study, mean ± SD", yerr=True, color="black")
    static = figure_chart(experiment, figure).spec()
    live = live_figures(experiment, knobs=[O2_IN])["flow"]
    bound = {binding.element for binding in live.bindings}
    blanked = json.loads(json.dumps(static))
    for plot in blanked["plots"]:
        for element in plot["elements"]:
            if element["id"] in bound:
                element["x"], element["y"] = [], []
    assert live.spec == blanked
    elements = [e for plot in live.spec["plots"] for e in plot["elements"]]
    unbound = [e for e in elements if e["id"] not in bound]
    assert len(bound) == 6
    # the rule of each plot at 60 min, the axis is in minutes
    rules = [e for e in unbound if e["kind"] == "rule"]
    assert [(r["value"], r["label"]) for r in rules] == [(60.0, "uptake doubles")] * 2
    # the key alone and the study data with the caps of their error bars
    keyed = {e["label"]: e for e in unbound if e["kind"] == "curve"}
    assert sorted(keyed) == ["study", "study, mean ± SD"]
    assert keyed["study, mean ± SD"]["x"] == []
    assert {e["error_cap"] for e in keyed.values()} == {3.0}


def test_a_knob_which_does_not_reproduce_the_experiment_is_refused() -> None:
    from examples.panels.lobule import FLOW, O2_IN
    from sbmlsim.live import live_figures

    experiment = _lobule_experiment()
    # the flow is the dimension of the scan the figure draws one line each of
    with pytest.raises(ContractError, match=r"knob 'flow' .*different values"):
        live_figures(experiment, knobs=[FLOW])
    # the default of a knob is the value the experiment ran with
    other = O2_IN.model_copy(update={"default": 0.3})
    with pytest.raises(ContractError, match=r"knob 'o2_in' .* to 0.3 at its default"):
        live_figures(experiment, knobs=[other])
    # a target the simulation sets at a change is set again after the knob
    vmax = Knob(id="vmax", label="uptake", target="vmax", min=0, max=1, default=1)
    with pytest.raises(ContractError, match=r"knob 'vmax' .*at a change"):
        live_figures(experiment, knobs=[vmax])


def test_an_underivable_figure_names_its_element() -> None:
    from sbmlsim.data import Data
    from sbmlsim.live import live_figures
    from sbmlsim.plot import Axis, Figure

    experiment = _lobule_experiment()
    figure = Figure(experiment=experiment, sid="drawn")
    plot = figure.create_plots(xaxis=Axis("time"), yaxis=Axis("ATP"))[0]
    # a curve of a function of a reduction over the time is no curve a page
    # evaluates time by time
    plot.curve(
        x=Data("time", task="task_flows"),
        y=Data(
            index="normalized",
            function="x / max(x)",
            variables={"x": Data("[O2_z20]", task="task_flows")},
        ),
        over="flow",
    )
    experiment._figures["drawn"] = figure
    with pytest.raises(
        ContractError, match=r"'e0' of the figure 'drawn'.*of a reduction"
    ):
        live_figures(experiment, figures=["drawn"])
    with pytest.raises(ContractError, match="no figures of the experiment"):
        live_figures(experiment, figures=["missing"])


def test_a_live_figure_draws_a_selection_over_another() -> None:
    """A curve over another selection than the time is a binding of a formula x."""
    from sbmlsim.data import Data
    from sbmlsim.live import live_figures
    from sbmlsim.plot import Axis, Figure

    experiment = _lobule_experiment()
    figure = Figure(experiment=experiment, sid="phase")
    plot = figure.create_plots(
        xaxis=Axis("oxygen", unit="µM"), yaxis=Axis("oxygen", unit="mmol/l")
    )[0]
    plot.curve(
        x=Data("[O2_z1]", task="task_flows"),
        y=Data("[O2_z20]", task="task_flows"),
        over="flow",
    )
    experiment._figures["phase"] = figure
    live = live_figures(experiment, figures=["phase"])["phase"]
    binding = live.bindings[0]
    assert (binding.x, binding.y, binding.reads) == (
        "[O2_z1]",
        "[O2_z20]",
        ("[O2_z1]", "[O2_z20]"),
    )
    assert binding.x_unit == "micromolar"
    assert all(s.x_unit is None for s in live.simulations.values())


def test_a_panel_of_the_steps_of_the_integrator_draws_no_band() -> None:
    steps = PanelSimulation(end=10.0, output="steps")
    Panel(id="p", title="p", knobs=(EGFR,), curves=(), simulation=steps)
    banded = steps.model_copy(update={"uncertainty": PanelUncertainty()})
    with pytest.raises(ValidationError, match=r"'p' outputs the steps .* band"):
        Panel(id="p", title="p", curves=(), simulation=banded)


# the scans of a page, `PageScan` and `AppPage.scan`

#: a range knob with named stops, the creatinine clearance of the HCTZ demo
CRCL_STOPS = Knob(
    id="crcl",
    label="creatinine clearance",
    unit="ml/min",
    kind="range",
    min=10.0,
    max=150.0,
    steps=8,
    choices=(Choice(label="normal", value=110.0), Choice(label="severe", value=20.0)),
    default=110.0,
)
#: a choice knob, the stages of the renal function
STAGES = Knob(
    id="stage",
    label="renal function",
    target="f_renal_function",
    kind="choice",
    choices=(
        Choice(label="impaired", value=0.4),
        Choice(label="mildly impaired", value=0.7),
        Choice(label="normal", value=1.0),
    ),
    default=1.0,
)


def test_a_scan_resolves_its_declared_values_as_they_are() -> None:
    scan = PageScan(knob="egfr", values=(1.0, 0.2, 0.6), on=True)
    assert scan.resolved(EGFR) is scan


def test_a_scan_of_points_resolves_to_the_grid_of_its_range_knob() -> None:
    resolved = PageScan(knob="egfr", points=3).resolved(EGFR)
    assert resolved == PageScan(knob="egfr", values=EGFR.values(3))
    assert resolved.values == (0.2, 0.6, 1.0)


def test_a_scan_of_no_values_resolves_to_the_stops_of_its_knob() -> None:
    # the named stops of a range knob, in the order the knob declares them
    stops = PageScan(knob="crcl", on=True).resolved(CRCL_STOPS)
    assert stops == PageScan(knob="crcl", values=(110.0, 20.0), on=True)
    # the choices of a choice knob
    assert PageScan(knob="stage").resolved(STAGES).values == (0.4, 0.7, 1.0)


@pytest.mark.parametrize(
    ("scan", "knob", "message"),
    [
        (PageScan(knob="egfr"), EGFR, "the knob has 0 stops"),
        (PageScan(knob="stage", points=3), STAGES, "a scan of a choice knob"),
        (PageScan(knob="egfr", points=3), DOSE, "is resolved with the knob 'dose'"),
    ],
)
def test_a_scan_which_its_knob_does_not_resolve_is_refused(
    scan: PageScan, knob: Knob, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        scan.resolved(knob)


def test_a_scan_of_more_stops_than_a_scan_has_values_is_refused() -> None:
    many = CRCL_STOPS.model_copy(
        update={
            "choices": tuple(
                Choice(label=str(k), value=10.0 + k) for k in range(MAX_SCAN_VALUES + 1)
            )
        }
    )
    with pytest.raises(ValueError, match=f"more than the {MAX_SCAN_VALUES}"):
        PageScan(knob="crcl").resolved(many)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"knob": "a knob"}, "is no SId"),
        ({"knob": "dose", "values": (1.0, 2.0), "points": 3}, "one of them"),
        ({"knob": "dose", "values": (1.0,)}, "two or more"),
        ({"knob": "dose", "values": (1.0, 2.0, 1.0)}, r"values \[1.0\] twice"),
        ({"knob": "dose", "values": (1.0, math.inf)}, "finite"),
        ({"knob": "dose", "points": 1}, "greater than or equal to 2"),
        ({"knob": "dose", "points": MAX_SCAN_VALUES + 1}, "less than or equal"),
        (
            {
                "knob": "dose",
                "values": tuple(float(k) for k in range(MAX_SCAN_VALUES + 1)),
            },
            f"at most {MAX_SCAN_VALUES} items",
        ),
    ],
)
def test_a_scan_which_declares_no_set_of_values_is_refused(
    fields: dict[str, Any], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        PageScan(**fields)


def test_a_page_dumps_its_scans() -> None:
    plain = AppPage(id="dose", title="Dose", panels=("plasma",))
    assert plain.model_dump(mode="json")["scan"] == []
    page = plain.model_copy(
        update={
            "scan": (
                PageScan(knob="dose"),
                PageScan(knob="egfr", values=(0.4, 1.0), on=True),
                PageScan(knob="crcl", points=4),
            )
        }
    )
    # every field is dumped, also at its default
    assert page.model_dump(mode="json")["scan"] == [
        {"knob": "dose", "values": [], "points": None, "on": False},
        {"knob": "egfr", "values": [0.4, 1.0], "points": None, "on": True},
        {"knob": "crcl", "values": [], "points": 4, "on": False},
    ]


def test_the_scans_of_a_page_round_trip_through_the_app_payload() -> None:
    page = AppPage(
        id="dose",
        title="Dose",
        panels=("plasma",),
        scan=(PageScan(knob="dose", on=True), PageScan(knob="egfr", points=3)),
    )
    app = App(title="HCTZ", pages=(page,))
    payload = app_payload(app)
    assert json.loads(json.dumps(payload)) == payload
    assert app_from_payload(payload) == app


def test_a_scan_without_on_round_trips_with_on_false() -> None:
    """A scan which leaves `on` unset dumps `on: false` and reads back as itself."""
    page = AppPage(
        id="dose", title="Dose", panels=("plasma",), scan=(PageScan(knob="dose"),)
    )
    app = App(title="HCTZ", pages=(page,))
    payload = app_payload(app)
    assert payload["pages"][0]["scan"] == [
        {"knob": "dose", "values": [], "points": None, "on": False}
    ]
    read = app_from_payload(json.loads(json.dumps(payload)))
    assert read == app
    assert read.pages[0].scan[0].on is False


@pytest.mark.parametrize(
    ("scan", "message"),
    [
        (
            (PageScan(knob="dose"), PageScan(knob="dose", points=3)),
            "knobs \\['dose'\\] twice",
        ),
        (
            (PageScan(knob="dose", on=True), PageScan(knob="egfr", on=True)),
            "one knob at a time",
        ),
        (tuple(PageScan(knob=f"k{k}") for k in range(MAX_KNOBS + 1)), "at most"),
    ],
)
def test_a_page_of_scans_it_cannot_offer_is_refused(
    scan: tuple[PageScan, ...], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        AppPage(id="dose", title="Dose", panels=("plasma",), scan=scan)


def test_a_function_whose_names_collide_derives_the_formula_it_draws() -> None:
    """The names of a function are replaced in one pass, so a replacement stays.

    `rate / Km` of the variable `rate`, the parameter `Km` of the model, and of
    the number `Km = 2.5` is `(Km) / (2.5)`, never `((2.5)) / (2.5)`, and the
    served formula is checked against the static curve when it is derived.
    """
    from examples.panels.lobule import LobuleFlow
    from sbmlsim.data import Data
    from sbmlsim.experiment import ExperimentRunner
    from sbmlsim.live import live_figures
    from sbmlsim.plot import Axis, Figure
    from sbmlsim.simulator import Simulator

    class Collision(LobuleFlow):
        @override
        def figures(self) -> dict[str, Figure]:
            figure = Figure(experiment=self, sid="collision")
            (plot,) = figure.create_plots(xaxis=Axis("time", unit="min"))
            plot.curve(
                x=Data("time", task="task_flows"),
                y=Data(
                    index="ratio",
                    function="rate / Km",
                    variables={"rate": Data("Km", task="task_flows")},
                    parameters={"Km": 2.5},
                ),
                over="flow",
            )
            return {"collision": figure}

    runner = ExperimentRunner(
        [Collision], simulator=Simulator(), base_path=Path("."), data_path=Path(".")
    )
    experiment = runner.experiments["Collision"]
    experiment.run(runner.simulator)
    live = live_figures(experiment)["collision"]
    assert {binding.y for binding in live.bindings} == {"(Km) / (2.5)"}
    assert {binding.reads for binding in live.bindings} == {("Km",)}


def test_a_selection_of_the_id_of_a_knob_is_the_selection_of_a_binding() -> None:
    """A binding reads no knob, so a knob whose id is a selection it draws is no conflict."""
    from examples.panels.lobule import O2_IN
    from sbmlsim.live import live_figures

    experiment = _lobule_experiment()
    knob = O2_IN.model_copy(update={"id": "[O2_z20]"})
    live = live_figures(experiment, knobs=[knob])["flow"]
    assert "[O2_z20]" in {binding.y for binding in live.bindings}


def test_a_steady_state_round_trips_through_the_payload() -> None:
    """A simulation which starts from a steady state and shifts its time."""
    from sbmlsim.panel import PanelSteadyState

    panel = Panel(
        id="p",
        title="p",
        curves=(PanelCurve(id="[S1]", label="S1"),),
        simulation=PanelSimulation(
            end=2880.0,
            steady_state=PanelSteadyState(
                absolute_tolerance=1e-12, relative_tolerance=1e-10, max_time=1e14
            ),
            time_shift=-1440.0,
        ),
    )
    payload = json.loads(json.dumps(panel_payload(panel)))
    assert payload["simulation"]["steady_state"] == {
        "absolute_tolerance": 1e-12,
        "relative_tolerance": 1e-10,
        "max_time": 1e14,
    }
    assert payload["simulation"]["time_shift"] == -1440.0
    assert panel_from_payload(payload) == panel
    # a simulation without them dumps both, the steady state as null
    plain = PanelSimulation(end=1.0).model_dump(mode="json")
    assert (plain["steady_state"], plain["time_shift"]) == (None, 0.0)


@pytest.mark.parametrize(
    "fields",
    [
        {"absolute_tolerance": 0.0},
        {"max_time": math.inf},
        {"relative_tolerance": -1.0},
        {"absolute_tolerance": math.nan},
        {"max_time": 0.0},
    ],
)
def test_a_steady_state_needs_positive_finite_tolerances(
    fields: dict[str, float],
) -> None:
    from sbmlsim.panel import PanelSteadyState

    with pytest.raises(ValidationError):
        PanelSteadyState(**fields)


def test_a_time_shift_is_finite() -> None:
    with pytest.raises(ValidationError):
        PanelSimulation(end=1.0, time_shift=math.inf)


def test_the_end_is_bounded_by_max_end() -> None:
    assert MAX_END == 1e6
    assert PanelSimulation(end=65760.0).end == 65760.0
    assert PanelSimulation(start=-MAX_END, end=MAX_END).start == -MAX_END
    with pytest.raises(ValidationError):
        PanelSimulation(end=1e6 + 1)
    with pytest.raises(ValidationError):
        PanelSimulation(start=-1e6 - 1, end=1.0)


#: a spec of one plot of two curves, `e0` and `e1`
_LIVE_SPEC: dict[str, Any] = {
    "plots": [
        {
            "elements": [
                {"id": "e0", "kind": "curve", "x": [], "y": []},
                {"id": "e1", "kind": "curve", "x": [], "y": []},
            ]
        }
    ]
}


def _live_figure(**bindings: dict[str, Any]) -> Any:
    """A live figure of three simulations whose bindings are given by element."""
    from sbmlsim.panel import LiveBinding, LiveFigure

    return LiveFigure(
        id="f",
        title="f",
        spec=_LIVE_SPEC,
        bindings=tuple(
            LiveBinding(element=element, **fields)
            for element, fields in bindings.items()
        ),
        simulations={
            f"task[{k}]": PanelSimulation(end=720.0, output="steps") for k in range(3)
        },
    )


@pytest.mark.parametrize(
    ("fields", "match"),
    [
        ({"y": "U"}, "neither"),
        (
            {"simulation": "task[0]", "points": ("task[1]",), "at": 720.0, "y": "U"},
            "both",
        ),
        ({"points": ("task[0]", "task[1]"), "x": "f", "y": "U"}, "'at'"),
        ({"simulation": "task[0]", "at": 720.0, "y": "U"}, "'at'"),
        ({"points": ("task[0]",), "at": 720.0, "y": "U"}, "'time'"),
        (
            {"points": ("task[0]",), "at": 720.0, "x": "f", "y": "U", "yerr": "s"},
            "error",
        ),
    ],
)
def test_a_binding_draws_one_simulation_or_points(
    fields: dict[str, Any], match: str
) -> None:
    from sbmlsim.panel import LiveBinding

    with pytest.raises(ValidationError, match=rf"'e0'.*{match}|{match}.*'e0'"):
        LiveBinding(element="e0", **fields)


def test_a_binding_of_points_names_simulations_of_the_figure() -> None:
    with pytest.raises(ValidationError, match=r"'e1'.*'task\[7\]'"):
        _live_figure(
            e0={"simulation": "task[0]", "y": "U"},
            e1={"points": ("task[0]", "task[7]"), "at": 720.0, "x": "f", "y": "U"},
        )


def test_a_live_figure_of_livefigure_1_is_refused() -> None:
    from sbmlsim.panel import LIVE_CONTRACT, live_from_payload, live_payload

    assert LIVE_CONTRACT == "livefigure/2"
    figure = _live_figure(e0={"simulation": "task[0]", "y": "U"})
    payload = {**live_payload(figure), "contract": "livefigure/1"}
    with pytest.raises(ContractError, match=r"livefigure/1.*livefigure/2"):
        live_from_payload(payload)


def test_a_live_figure_of_points_round_trips_through_its_payload() -> None:
    from sbmlsim.panel import live_from_payload, live_payload

    figure = _live_figure(
        e0={"simulation": "task[0]", "y": "U"},
        e1={
            "points": ("task[0]", "task[1]", "task[2]"),
            "at": 720.0,
            "x": "f",
            "y": "U",
        },
    )
    payload = json.loads(json.dumps(live_payload(figure)))
    bindings = {binding["element"]: binding for binding in payload["bindings"]}
    # every field of a binding is written, also the ones it leaves unset
    assert (bindings["e0"]["points"], bindings["e0"]["at"]) == ([], None)
    assert bindings["e1"]["simulation"] is None
    assert bindings["e1"]["points"] == ["task[0]", "task[1]", "task[2]"]
    assert bindings["e1"]["at"] == 720.0
    assert live_from_payload(payload) == figure
    assert figure.bindings[0].simulations == ("task[0]",)
    assert figure.bindings[1].simulations == ("task[0]", "task[1]", "task[2]")
    # the run of a simulation keeps the selections of every binding it draws
    assert [curve.id for curve in figure.run_panel("task[0]").curves] == ["U", "f"]
    assert [curve.id for curve in figure.run_panel("task[2]").curves] == ["f", "U"]


def test_the_element_of_a_live_figure_may_carry_points() -> None:
    from sbmlsim.serve.payload import LiveElementPayload

    element = LiveElementPayload(
        simulation=None,
        points=["task[0]", "task[1]"],
        x=[0.5, 1.0],
        y=[1.0, None],
        x_unit=None,
        unit="mmol",
    )
    assert element.model_dump(mode="json")["points"] == ["task[0]", "task[1]"]
    one = LiveElementPayload(simulation="task[0]", x=[], y=[], x_unit=None, unit=None)
    assert one.model_dump(mode="json")["points"] is None


def test_a_curve_of_points_reads_simulations_of_one_variant() -> None:
    """The formulas of a binding are compiled against the model of one variant."""
    from sbmlsim.panel import LiveBinding, LiveFigure

    with pytest.raises(ValidationError, match=r"'e0'.*\['None', 'female'\]"):
        LiveFigure(
            id="f",
            title="f",
            spec=_LIVE_SPEC,
            bindings=(
                LiveBinding(element="e0", points=("a", "b"), at=1.0, x="f", y="U"),
            ),
            simulations={
                "a": PanelSimulation(end=1.0),
                "b": PanelSimulation(end=1.0, variant="female"),
            },
        )


def test_the_seed_of_a_band_is_at_most_64_bits() -> None:
    """A larger seed passed startup and failed every request, the core takes a u64."""
    assert PanelUncertainty(seed=MAX_SEED).seed == 2**64 - 1
    with pytest.raises(ValidationError, match="less than or equal to"):
        PanelUncertainty(seed=2**64)
