"""The observables of a run, compiled against its model."""

import pickle

import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.model import SBMLModel
from sbmlsim.simulation import PK, Change, Custom, Formula, ObservableKind, Simulation
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.observables import (
    FormulaNode,
    compile_observables,
    identity_graph,
)
from sbmlsim.simulator.plan import Plan
from sbmlsim.units import ureg
from tests.simulator.models import (
    auc_of_c,
    sbml,
    sbml_pk,
)

SCALAR, TIMECOURSE = ObservableKind.SCALAR, ObservableKind.TIMECOURSE


@pytest.fixture(scope="module")
def pk_model() -> SBMLModel:
    return Simulator().load(sbml_pk())


@pytest.fixture(scope="module")
def plan(pk_model: SBMLModel) -> Plan:
    simulation = Simulation(end=48, changes=[Change(0, {"PODOSE": Q(100, "mg")})])
    return Simulator().compile(pk_model, simulation)


def _equal(unit: str, expected: str) -> bool:
    return ureg.Quantity(1.0, unit).to(expected).magnitude == pytest.approx(1.0)


def test_has_selection(pk_model: SBMLModel) -> None:
    for name in ("time", "C", "[C]", "ke", "V", "absorption"):
        assert pk_model.has_selection(name)
    assert not pk_model.has_selection("nope")


def test_the_kinds_follow_what_a_formula_reads(pk_model: SBMLModel) -> None:
    graph = compile_observables(
        [
            Formula("c", "[C]"),
            Formula("cmax", "max(c)"),
            Formula("rel", "c / cmax"),
            Formula("two", "2"),
            Formula("late", "at(c, 10) + cmax"),
        ],
        pk_model,
    )
    assert graph.kinds["c"] is TIMECOURSE and graph.kinds["rel"] is TIMECOURSE
    assert graph.kinds["cmax"] is SCALAR and graph.kinds["two"] is SCALAR
    assert graph.kinds["late"] is SCALAR
    assert graph.timecourses == ("c", "rel") and graph.scalars == (
        "cmax",
        "two",
        "late",
    )
    assert graph.selections == ("[C]",)


def test_the_units_are_derived(pk_model: SBMLModel) -> None:
    graph = compile_observables(
        [
            Formula("c", "[C]"),
            Formula("rel", "c / max(c)"),
            Formula("exposure", "mean(c) * time"),
        ],
        pk_model,
    )
    assert _equal(graph.units["c"], "mg/l")
    assert _equal(graph.units["rel"], "dimensionless")
    assert _equal(graph.units["exposure"], "mg*hr/l")


def test_a_declared_unit_converts_the_values(pk_model: SBMLModel) -> None:
    graph = compile_observables([Formula("c", "[C]", unit="ng/ml")], pk_model)
    (node,) = graph.nodes
    assert graph.units["c"] == "nanogram / milliliter"
    assert isinstance(node, FormulaNode)
    assert node.factor == pytest.approx(1000.0)
    with pytest.raises(ValueError, match="cannot be converted"):
        compile_observables([Formula("c", "[C]", unit="hr")], pk_model)


def test_a_unit_which_cannot_be_derived_is_declared(
    pk_model: SBMLModel,
) -> None:
    with pytest.raises(ValueError, match="unit="):
        compile_observables([Formula("high", "piecewise(1, [C] > 2, 0)")], pk_model)
    graph = compile_observables(
        [Formula("high", "piecewise(1, [C] > 2, 0)", unit="dimensionless")], pk_model
    )
    assert graph.units["high"] == "dimensionless"


def test_the_symbols_are_checked(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="'nope'"):
        compile_observables([Formula("x", "nope * 2")], pk_model)
    with pytest.raises(ValueError, match="selections of the model"):
        compile_observables([Formula("ke", "2")], pk_model)
    with pytest.raises(ValueError, match="Two observables"):
        compile_observables([Formula("x", "1"), Formula("x", "2")], pk_model)


def test_a_cycle_is_reported(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="cycle: a -> b -> a"):
        compile_observables([Formula("a", "b + 1"), Formula("b", "a * 2")], pk_model)
    with pytest.raises(ValueError, match="cycle"):
        compile_observables([Formula("a", "a + 1")], pk_model)


def test_the_time_of_at_is_no_timecourse(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="at"):
        compile_observables([Formula("x", "at([C], [C])")], pk_model)


def test_keep_and_the_observables_it_needs(pk_model: SBMLModel) -> None:
    observables = [
        Formula("c", "[C]"),
        Formula("cmax", "max(c)"),
        Formula("rel", "c / cmax"),
        Formula("unused", "ke * 2"),
    ]
    graph = compile_observables(observables, pk_model, keep=["rel"])
    assert graph.keep == ("rel",)
    assert [node.id for node in graph.nodes] == ["c", "cmax", "rel"]
    assert graph.selections == ("[C]",)
    with pytest.raises(ValueError, match="'nope'"):
        compile_observables(observables, pk_model, keep=["nope"])
    with pytest.raises(TypeError):
        compile_observables(observables, pk_model, keep="rel")


def test_the_id_of_a_pk_observable_keeps_its_parameters(
    pk_model: SBMLModel, plan: Plan
) -> None:
    observables = [
        PK("p", "[C]", dose="PODOSE", route="oral"),
        Formula("ratio", "p.auc_inf_obs / p.cmax"),
    ]
    graph = compile_observables(observables, pk_model, keep=["p"], plans=[plan])
    assert "p.cmax" in graph.keep and "p.flags" in graph.keep
    assert "ratio" not in graph.keep
    assert graph.doses == ("PODOSE",)
    full = compile_observables(observables, pk_model, plans=[plan])
    assert _equal(full.units["ratio"], "hr")
    with pytest.raises(ValueError, match=r"p\.nope"):
        compile_observables(
            [*observables, Formula("x", "p.nope")], pk_model, plans=[plan]
        )


def test_the_graph_of_a_run_without_observables(pk_model: SBMLModel) -> None:
    graph = compile_observables(None, pk_model)
    expected = tuple(s for s in pk_model.selections or [] if s != "time")
    assert graph.selections == expected and graph.keep == expected
    assert graph.nodes == () and graph.scalars == ()
    assert identity_graph(["[C]", "ke"], keep=["ke"]).keep == ("ke",)


def test_a_run_without_observables_simulates_only_the_kept_selections(
    pk_model: SBMLModel,
) -> None:
    """roadrunner computed every selection of the model for a run which keeps one.

    A scan of midazolam which kept one of its 267 selections took 6.1 ms per
    point instead of 1.3 ms.
    """
    graph = compile_observables(None, pk_model, keep=["[C]"])
    assert graph.selections == ("[C]",)
    assert graph.keep == ("[C]",)
    assert graph.outputs == ("[C]",)
    with pytest.raises(ValueError, match="neither an observable"):
        compile_observables(None, pk_model, keep=["nope"])


T = np.array([[0.0, 1.0, 2.0, 3.0], [0.0, 1.0, 2.0, np.nan]])
C = np.array([[0.0, 4.0, 2.0, 1.0], [0.0, 8.0, 4.0, np.nan]])


def test_the_graph_pickles(pk_model: SBMLModel, plan: Plan) -> None:
    graph = compile_observables(
        [
            Formula("c", "[C]"),
            PK("p", "[C]", dose="PODOSE", route="oral"),
            Custom("auc", auc_of_c, "mg*hr/l", symbols=["[C]"]),
        ],
        pk_model,
        plans=[plan],
    )
    again = pickle.loads(pickle.dumps(graph))
    assert again.keep == graph.keep and again.units == graph.units


def test_a_model_without_units_is_dimensionless() -> None:
    model = Simulator().load(sbml())
    graph = compile_observables([Formula("a", "[A] + 1")], model)
    assert graph.units["a"] == "dimensionless"


def test_a_declared_unit_and_its_source_are_mixed_scales(
    pk_model: SBMLModel,
) -> None:
    remedy = r"different scale.*declare one of them as a Formula with unit=\.\.\."
    with pytest.raises(ValueError, match=remedy):
        compile_observables(
            [
                Formula("c", "[C]", unit="ng/ml"),
                Formula("diff", "c - [C]", unit="mg/l"),
            ],
            pk_model,
        )


def test_a_formula_which_mixes_scales_is_refused(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="different scale"):
        compile_observables(
            [
                Custom("small", auc_of_c, "ng/ml", symbols=["[C]"]),
                Formula("x", "small - [C]"),
            ],
            pk_model,
        )


def test_the_time_of_at_has_the_time_unit(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="time unit"):
        compile_observables([Formula("x", "at([C], max([C]))")], pk_model)
    graph = compile_observables(
        [Formula("t0", "1", unit="hr"), Formula("x", "at([C], t0)")], pk_model
    )
    assert graph.kinds["x"] is SCALAR
    with pytest.raises(ValueError, match="'minute'"):
        compile_observables(
            [Formula("t0", "1", unit="min"), Formula("x", "at([C], t0)")], pk_model
        )


def test_a_declared_unit_of_a_unitless_formula_is_taken() -> None:
    model = Simulator().load(sbml())
    graph = compile_observables(
        [Formula("a", "[A]", unit="mmol/l"), Formula("t", "24", unit="hr")], model
    )
    assert graph.units["a"] == "millimole / liter" and graph.units["t"] == "hour"
    assert all(node.factor == 1.0 for node in graph.nodes)  # ty: ignore[missing-union-attribute]


def test_a_real_dimensionless_unit_is_converted(pk_model: SBMLModel) -> None:
    with pytest.raises(ValueError, match="cannot be converted"):
        compile_observables([Formula("r", "[C] / max([C])", unit="mmol/l")], pk_model)


def test_keep_names_selections_next_to_observables(
    pk_model: SBMLModel,
) -> None:
    graph = compile_observables(
        [Formula("cmax", "max([C])")], pk_model, keep=["cmax", "[C]", "C"]
    )
    assert graph.keep == ("cmax", "[C]", "C")
    assert graph.kinds["[C]"] is TIMECOURSE and graph.kinds["C"] is TIMECOURSE
    assert set(graph.selections) == {"[C]", "C"}
    assert graph.units["[C]"] == (pk_model.uinfo.get("[C]", "") or "")
    assert graph.timecourses == ("[C]", "C") and graph.scalars == ("cmax",)
    with pytest.raises(
        ValueError, match="neither an observable of the run nor a selection"
    ):
        compile_observables(
            [Formula("cmax", "max([C])")], pk_model, keep=["cmax", "nope"]
        )
