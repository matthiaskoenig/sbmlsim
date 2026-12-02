import itertools
import json
from dataclasses import dataclass

import numpy as np
import pytest
import scipy.stats

from sbmlsim.population.compiler import (
    CompiledPopulation,
    compile_population,
    evaluate_population,
)
from sbmlsim.population.distributions import (
    LogNormal,
    Lookup,
    Measured,
    MultivariateNormal,
    MvnTable,
    Normal,
)
from sbmlsim.simulator.formula import compile_formula


@dataclass(frozen=True)
class K:
    id: str
    default: float
    optional: bool = False


KNOBS = (
    K("bw", 70.0),
    K("age", 50.0),
    K("liver_volume", 1500.0, optional=True),
    K("blood_flow", 1400.0, optional=True),
)
TABLES = (
    MvnTable(mean=(25.0, 20.0), covariance=((16.0, 6.0), (6.0, 9.0))),
    MvnTable(mean=(22.0, 18.0), covariance=((12.0, -4.0), (-4.0, 7.0))),
    MvnTable(mean=(19.0, 15.0), covariance=((9.0, 2.5), (2.5, 4.0))),
)
FOATP = LogNormal(name="F", s=0.5677538925680843, scale=0.85114545611249)
MVN = MultivariateNormal(
    names=("V", "Q"), by=Lookup(knob="age", edges=(40.0, 65.0), tables=TABLES)
)
MEASURED = (
    Measured(name="V", value="liver_volume / bw", cv=0.05),
    Measured(name="Q", value="blood_flow / bw", cv=0.05),
)


def compiled(
    measured: tuple[Measured, ...] = MEASURED,
    targets: dict[str, str] | None = None,
) -> CompiledPopulation:
    return compile_population(KNOBS, [FOATP, MVN], measured, targets or {})


def normal_scores(n: int, k: int, seed: int = 1) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, k))


def test_the_layout_numbers_draws_then_coordinates_then_measured() -> None:
    c = compiled()
    assert [(u.index, u.draw, u.role) for u in c.layout] == [
        (0, "F", "draw"),
        (1, "V", "coordinate"),
        (2, "Q", "coordinate"),
        (3, "V", "measured"),
        (4, "Q", "measured"),
    ]
    assert c.scores == 5
    assert list(c.draws) == ["F", "V", "Q"]


@pytest.mark.parametrize(
    ("age", "cls"), [(30.0, 0), (40.0, 0), (50.0, 1), (65.0, 1), (70.0, 2)]
)
def test_a_formula_is_the_cholesky_of_its_class(age: float, cls: int) -> None:
    c = compiled()
    knobs = {"bw": 70.0, "age": age, "liver_volume": None, "blood_flow": None}
    draws = evaluate_population(c, knobs, np.array([[0.0, 1.0, 2.0, 0.0, 0.0]]))
    mean = np.array(TABLES[cls].mean)
    L = np.linalg.cholesky(np.array(TABLES[cls].covariance))
    z0, z1 = np.float64(1.0), np.float64(2.0)
    # the left-associated sums of the formulas, term by term
    assert draws["V"][0] == mean[0] + L[0, 0] * z0
    assert draws["Q"][0] == mean[1] + L[1, 0] * z0 + L[1, 1] * z1
    assert draws["F"][0] == 0.85114545611249 * np.exp(0.5677538925680843 * 0.0)
    np.testing.assert_allclose(
        [draws["V"][0], draws["Q"][0]], mean + L @ [1.0, 2.0], rtol=1e-14
    )


def test_a_lognormal_matches_scipy() -> None:
    c = compiled()
    scores = normal_scores(200_000, c.scores)
    draws = evaluate_population(c, {"bw": 70.0, "age": 50.0}, scores)
    dist = scipy.stats.lognorm(0.5677538925680843, scale=0.85114545611249)
    assert scipy.stats.kstest(draws["F"], dist.cdf).statistic < 0.005


@pytest.mark.parametrize(("age", "cls"), [(30.0, 0), (50.0, 1), (80.0, 2)])
def test_the_classes_have_their_moments(age: float, cls: int) -> None:
    c = compiled()
    n = 200_000
    draws = evaluate_population(c, {"bw": 70.0, "age": age}, normal_scores(n, 5))
    x = np.stack([draws["V"], draws["Q"]])
    mean = np.array(TABLES[cls].mean)
    cov = np.array(TABLES[cls].covariance)
    se = np.sqrt(np.diag(cov) / n)
    assert np.all(np.abs(x.mean(axis=1) - mean) < 3 * se)
    scale = np.sqrt(np.outer(np.diag(cov), np.diag(cov)))
    assert np.all(np.abs(np.cov(x) - cov) < 0.02 * scale)


@pytest.mark.parametrize(("age", "cls"), [(30.0, 0), (50.0, 1), (80.0, 2)])
def test_a_measured_coordinate_conditions_the_other(age: float, cls: int) -> None:
    c = compiled()
    v, bw = 1750.0, 70.0
    knobs = {"bw": bw, "age": age, "liver_volume": v, "blood_flow": None}
    draws = evaluate_population(c, knobs, normal_scores(1_000_000, 5))
    V, Q = draws["V"], draws["Q"]
    assert V.mean() == pytest.approx(v / bw, rel=0.02)
    assert V.std() == pytest.approx(0.05 * v / bw, rel=0.02)
    S = np.array(TABLES[cls].covariance)
    slope, intercept = np.polyfit(V, Q, 1)
    residual = Q - (slope * V + intercept)
    assert slope == pytest.approx(S[1, 0] / S[0, 0], rel=0.02)
    assert residual.var() == pytest.approx(S[1, 1] - S[1, 0] ** 2 / S[0, 0], rel=0.02)
    mean = np.array(TABLES[cls].mean)
    expected = mean[1] + S[1, 0] / S[0, 0] * (v / bw - mean[0])
    assert abs(Q.mean() - expected) < 3 * Q.std() / np.sqrt(Q.size)


def test_the_other_coordinate_conditions_alike() -> None:
    c = compiled()
    knobs = {"bw": 70.0, "age": 50.0, "liver_volume": None, "blood_flow": 1400.0}
    draws = evaluate_population(c, knobs, normal_scores(1_000_000, 5))
    V, Q = draws["V"], draws["Q"]
    assert Q.mean() == pytest.approx(20.0, rel=0.02)
    S = np.array(TABLES[1].covariance)
    slope, _ = np.polyfit(Q, V, 1)
    residual = V - np.polyval(np.polyfit(Q, V, 1), Q)
    assert slope == pytest.approx(S[0, 1] / S[1, 1], rel=0.02)
    assert residual.var() == pytest.approx(S[0, 0] - S[0, 1] ** 2 / S[1, 1], rel=0.02)


def test_both_measured_are_independent() -> None:
    c = compiled()
    knobs = {"bw": 70.0, "age": 50.0, "liver_volume": 1750.0, "blood_flow": 1400.0}
    draws = evaluate_population(c, knobs, normal_scores(200_000, 5))
    assert abs(np.corrcoef(draws["V"], draws["Q"])[0, 1]) < 0.01
    assert draws["Q"].mean() == pytest.approx(20.0, rel=0.01)


def test_the_draws_read_no_draws() -> None:
    """Two measured coordinates form no cycle of initial assignments (F1)."""
    c = compiled()
    for formula in c.draws.values():
        assert not set(compile_formula(formula).symbols) & set(c.draws)


S3 = ((4.0, 1.2, 0.8), (1.2, 9.0, 2.1), (0.8, 2.1, 1.0))
TABLES3 = (
    MvnTable(mean=(10.0, 20.0, 3.0), covariance=S3),
    MvnTable(
        mean=(8.0, -2.0, 5.0),
        covariance=((2.0, -0.3, 0.1), (-0.3, 3.0, 0.4), (0.1, 0.4, 0.5)),
    ),
)
KNOBS3 = (
    K("bw", 70.0),
    K("x", 1.0),
    K("a", 700.0, optional=True),
    K("b", 25.0, optional=True),
    K("c", 2.5, optional=True),
)
MEASURED3 = (
    Measured(name="A", value="a / bw", cv=0.05),
    Measured(name="B", value="b", cv=0.1),
    Measured(name="C", value="c", cv=0.2),
)


@pytest.mark.parametrize(("x", "cls"), [(0.5, 0), (2.0, 1)])
def test_three_coordinates_compile_every_subset(x: float, cls: int) -> None:
    mvn = MultivariateNormal(
        names=("A", "B", "C"), by=Lookup(knob="x", edges=(1.0,), tables=TABLES3)
    )
    c = compile_population(KNOBS3, [mvn], MEASURED3, {})
    assert c.scores == 6
    scores = normal_scores(7, 6, seed=3)
    mean = np.array(TABLES3[cls].mean)
    cov = np.array(TABLES3[cls].covariance)
    values = {"bw": 70.0, "a": 700.0, "b": 25.0, "c": 2.5}
    measured = {
        0: np.float64(700.0) / np.float64(70.0) * (1.0 + 0.05 * scores[:, 3]),
        1: np.float64(25.0) * (1.0 + 0.1 * scores[:, 4]),
        2: np.float64(2.5) * (1.0 + 0.2 * scores[:, 5]),
    }
    knob = {0: "a", 1: "b", 2: "c"}
    branches = 0
    for size in (1, 2, 3):
        for subset in itertools.combinations(range(3), size):
            branches += 1
            knobs = {"bw": 70.0, "x": x} | {
                knob[i]: (values[knob[i]] if i in subset else None) for i in range(3)
            }
            draws = evaluate_population(c, knobs, scores)
            got = [draws["A"], draws["B"], draws["C"]]
            u = [i for i in range(3) if i not in subset]
            m = list(subset)
            if u:
                B = np.linalg.solve(cov[np.ix_(m, m)], cov[np.ix_(m, u)]).T
                L = np.linalg.cholesky(cov[np.ix_(u, u)] - B @ cov[np.ix_(m, u)])
            for i in m:
                assert np.array_equal(got[i], measured[i])
            for a, i in enumerate(u):
                expected = np.full(7, mean[i])
                for b, j in enumerate(m):
                    expected = expected + B[a, b] * (measured[j] - mean[j])
                for d in range(a + 1):
                    expected = expected + L[a, d] * scores[:, u[d]]
                assert np.array_equal(got[i], expected), (subset, i)
    assert branches == 7


def test_a_covariance_which_is_not_positive_definite_is_refused() -> None:
    bad = MvnTable(mean=(1.0, 2.0), covariance=((1.0, 2.0), (2.0, 1.0)))
    mvn = MultivariateNormal(
        names=("V", "Q"), by=Lookup(knob="age", edges=(40.0,), tables=(TABLES[0], bad))
    )
    with pytest.raises(
        ValueError, match=r"class 1 \(age > 40\.0\).*not positive definite"
    ):
        compile_population(KNOBS, [mvn], (), {})
    single = MultivariateNormal(names=("V", "Q"), table=bad)
    with pytest.raises(ValueError, match=r"\('V', 'Q'\).*not positive definite"):
        compile_population(KNOBS, [single], (), {})


def test_a_measured_value_reads_one_optional_knob() -> None:
    for value in ("bw", "liver_volume + blood_flow", "liver_volume * k"):
        with pytest.raises(ValueError, match="'V'"):
            compiled(measured=(Measured(name="V", value=value, cv=0.05),))
    # one optional knob and any number of required ones (F3)
    c = compiled(measured=(Measured(name="V", value="liver_volume / bw", cv=0.05),))
    assert c.optional == ("liver_volume",)


def test_a_measured_univariate_draw() -> None:
    c = compiled(measured=(Measured(name="F", value="liver_volume / bw", cv=0.1),))
    scores = normal_scores(4, c.scores)
    known = evaluate_population(c, {"liver_volume": 700.0}, scores)
    expected = np.float64(700.0) / np.float64(70.0) * (1.0 + 0.1 * scores[:, 3])
    assert np.array_equal(known["F"], expected)
    unknown = evaluate_population(c, {}, scores)
    assert np.array_equal(
        unknown["F"], 0.85114545611249 * np.exp(0.5677538925680843 * scores[:, 0])
    )


def test_unknown_symbols_go_to_the_model() -> None:
    c = compiled(
        targets={
            "f_bloodflow": "Q/(COBW*60*FQh)",
            "FVli": "V/1000",
            "BW": "bw",
            "f_known": "known_liver_volume",
        }
    )
    assert c.model_symbols == frozenset({"COBW", "FQh"})
    assert c.targets["f_bloodflow"] == "Q/(COBW*60*FQh)"
    assert c.optional == ("liver_volume", "blood_flow")
    for bad in ("score_0", "known_nothing"):
        with pytest.raises(ValueError, match=r"'T'.*reserved"):
            compiled(targets={"T": bad})
    with pytest.raises(ValueError, match=r"'T'.*knob 'bw' is not optional"):
        compiled(targets={"T": "known_bw"})
    with pytest.raises(ValueError, match="'T'"):
        compiled(targets={"T": "1 +"})


def test_an_unknown_optional_knob_reads_its_default() -> None:
    x = Normal(name="X", mean="liver_volume", sd="known_liver_volume + 1")
    with pytest.raises(ValueError, match="'X'"):
        compile_population(KNOBS, [x], (), {})
    x = Normal(name="X", mean="liver_volume", sd=2.0)
    c = compile_population(KNOBS, [x, MVN], MEASURED, {"T": "known_liver_volume * X"})
    scores = normal_scores(3, c.scores)
    unknown = evaluate_population(c, {"liver_volume": None}, scores)
    assert np.array_equal(unknown["X"], 1500.0 + 2.0 * scores[:, 0])
    mean = np.array(TABLES[1].mean)
    L = np.linalg.cholesky(np.array(TABLES[1].covariance))
    assert np.array_equal(unknown["V"], mean[0] + L[0, 0] * scores[:, 1])
    known = evaluate_population(c, {"liver_volume": 1000.0}, scores)
    assert np.array_equal(known["X"], 1000.0 + 2.0 * scores[:, 0])
    assert np.array_equal(
        known["V"], np.float64(1000.0) / np.float64(70.0) * (1.0 + 0.05 * scores[:, 3])
    )


def test_the_parts_are_checked() -> None:
    with pytest.raises(ValueError, match="'bw'"):
        compile_population(KNOBS, [Normal(name="bw", mean=1.0, sd=1.0)], (), {})
    with pytest.raises(ValueError, match="'F'"):
        compile_population(KNOBS, [FOATP, FOATP], (), {})
    with pytest.raises(ValueError, match="'V'"):
        compile_population(KNOBS, [Normal(name="V", mean=1.0, sd=1.0), MVN], (), {})
    with pytest.raises(ValueError, match="'Z'"):
        compiled(measured=(Measured(name="Z", value="liver_volume", cv=0.1),))
    with pytest.raises(ValueError, match="'V'"):
        compiled(measured=(MEASURED[0], MEASURED[0]))
    lookup = MultivariateNormal(
        names=("V", "Q"), by=Lookup(knob="height", edges=(40.0, 65.0), tables=TABLES)
    )
    with pytest.raises(ValueError, match="'height'"):
        compile_population(KNOBS, [lookup], (), {})
    with pytest.raises(ValueError, match=r"'X'.*'k'"):
        compile_population(KNOBS, [Normal(name="X", mean="k", sd=1.0)], (), {})
    with pytest.raises(ValueError, match="'X'"):
        compile_population(KNOBS, [Normal(name="X", mean="F", sd=1.0), FOATP], (), {})


def test_the_numbers_are_the_doubles() -> None:
    c = compiled()
    assert "0.5677538925680843" in c.draws["F"]
    L = np.linalg.cholesky(np.array(TABLES[0].covariance))
    assert repr(float(L[1, 1])) in c.draws["Q"]


def test_the_scores_must_match_the_layout() -> None:
    with pytest.raises(ValueError, match="5"):
        evaluate_population(compiled(), {}, np.zeros((3, 4)))
    with pytest.raises(ValueError, match="'nothing'"):
        evaluate_population(compiled(), {"nothing": 1.0}, np.zeros((3, 5)))


def test_the_payload_is_json() -> None:
    c = compiled(targets={"FVli": "V/1000"})
    payload = c.payload()
    assert json.loads(json.dumps(payload)) == payload
    assert payload["scores"] == 5
    assert payload["layout"][3] == {"index": 3, "draw": "V", "role": "measured"}
    assert payload["draws"] == dict(c.draws)
    assert payload["targets"] == {"FVli": "V/1000"}
    assert payload["optional"] == ["liver_volume", "blood_flow"]
    assert payload["model_symbols"] == []
    assert payload["defaults"]["bw"] == 70.0
    assert payload["required"] == ["bw", "age"]


def test_a_lookup_without_edges_is_one_class() -> None:
    mvn = MultivariateNormal(
        names=("V", "Q"), by=Lookup(knob="age", edges=(), tables=(TABLES[0],))
    )
    c = compile_population(KNOBS, [mvn], (), {})
    assert "piecewise" not in c.draws["Q"]
    bad = MvnTable(mean=(1.0, 2.0), covariance=((1.0, 2.0), (2.0, 1.0)))
    mvn = MultivariateNormal(
        names=("V", "Q"), by=Lookup(knob="age", edges=(), tables=(bad,))
    )
    with pytest.raises(ValueError, match="class 0"):
        compile_population(KNOBS, [mvn], (), {})


@pytest.mark.parametrize("knob", ["known_x", "score_0", "known_bw"])
def test_a_knob_id_must_not_take_a_reserved_symbol(knob: str) -> None:
    knobs = (K("x", 1.0, optional=True), K(knob, 5.0))
    with pytest.raises(ValueError, match=rf"'{knob}'.*reserved"):
        compile_population(knobs, [FOATP], (), {})


def test_none_is_refused_for_a_required_knob() -> None:
    c = compiled()
    scores = np.zeros((2, 5))
    with pytest.raises(ValueError, match="'bw' is not optional"):
        evaluate_population(c, {"bw": None}, scores)
    # left out, it takes its default
    left_out = evaluate_population(c, {"liver_volume": 700.0}, scores)
    with_default = evaluate_population(c, {"bw": 70.0, "liver_volume": 700.0}, scores)
    assert np.array_equal(left_out["V"], with_default["V"])


@pytest.mark.parametrize(("age", "cls"), [(40.0, 0), (65.0, 1)])
def test_a_conditioned_branch_at_a_class_edge(age: float, cls: int) -> None:
    c = compiled()
    scores = normal_scores(5, 5, seed=7)
    knobs = {"bw": 70.0, "age": age, "liver_volume": 1750.0, "blood_flow": None}
    draws = evaluate_population(c, knobs, scores)
    mean = np.array(TABLES[cls].mean)
    S = np.array(TABLES[cls].covariance)
    B = np.linalg.solve(S[:1, :1], S[:1, 1:]).T
    L = np.linalg.cholesky(S[1:, 1:] - B @ S[:1, 1:])
    x = np.float64(1750.0) / np.float64(70.0) * (1.0 + 0.05 * scores[:, 3])
    assert np.array_equal(draws["V"], x)
    expected = mean[1] + B[0, 0] * (x - mean[0]) + L[0, 0] * scores[:, 2]
    assert np.array_equal(draws["Q"], expected)


def test_a_lookup_knob_at_its_default() -> None:
    scores = normal_scores(5, 5, seed=11)
    knobs = {"bw": 70.0, "liver_volume": 1750.0}
    # the knob of the lookup left out is at its default, age 50, the class 1
    left_out = evaluate_population(compiled(), knobs, scores)
    explicit = evaluate_population(compiled(), knobs | {"age": 50.0}, scores)
    other = evaluate_population(compiled(), knobs | {"age": 30.0}, scores)
    assert np.array_equal(left_out["Q"], explicit["Q"])
    assert not np.array_equal(left_out["Q"], other["Q"])
    # an optional knob of a lookup which is unknown is at its default
    optional = (K("bw", 70.0), K("age", 30.0, optional=True), *KNOBS[2:])
    c = compile_population(optional, [FOATP, MVN], MEASURED, {})
    unknown = evaluate_population(c, {"age": None, "liver_volume": 1750.0}, scores)
    assert np.array_equal(unknown["Q"], other["Q"])
