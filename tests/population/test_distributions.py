import pytest
from pydantic import ValidationError

from sbmlsim.population.distributions import (
    MAX_POPULATION_COORDINATES,
    LogNormal,
    Lookup,
    Measured,
    MultivariateNormal,
    MvnTable,
    Normal,
)

T2 = MvnTable(mean=(1.0, 2.0), covariance=((1.0, 0.5), (0.5, 2.0)))


def test_a_normal_takes_numbers_and_formulas() -> None:
    assert Normal(name="X", mean=1.0, sd="0.1*bw").sd == "0.1*bw"
    for bad in (0.0, -1.0, "", float("nan")):
        with pytest.raises(ValidationError):
            Normal(name="X", mean=1.0, sd=bad)


def test_a_lognormal_is_scipys() -> None:
    d = LogNormal(name="FOATP1B3", s=0.5677538925680843, scale=0.85114545611249)
    back = LogNormal.model_validate(d.model_dump(mode="json"))
    assert back == d
    assert back.s == 0.5677538925680843 and back.scale == 0.85114545611249


def test_a_multivariate_normal_has_one_source() -> None:
    lookup = Lookup(knob="age", edges=(40.0,), tables=(T2, T2))
    with pytest.raises(ValidationError):
        MultivariateNormal(names=("A", "B"), by=lookup, table=T2)
    with pytest.raises(ValidationError):
        MultivariateNormal(names=("A", "B"))
    with pytest.raises(ValidationError):
        MultivariateNormal(names=("A", "A"), table=T2)
    with pytest.raises(ValidationError):
        MultivariateNormal(names=("A", "1B"), table=T2)
    assert MultivariateNormal(names=("A", "B"), table=T2).table == T2
    t4 = MvnTable(mean=(0.0,) * 4, covariance=tuple((1.0,) * 4 for _ in range(4)))
    with pytest.raises(ValidationError, match="MAX_POPULATION_COORDINATES"):
        MultivariateNormal(names=("A", "B", "C", "D"), table=t4)
    assert MAX_POPULATION_COORDINATES == 3


def test_a_table_must_match_the_names() -> None:
    t3 = MvnTable(mean=(0.0,) * 3, covariance=tuple((1.0,) * 3 for _ in range(3)))
    with pytest.raises(ValidationError, match="3 coordinates, not 2"):
        MultivariateNormal(names=("A", "B"), table=t3)
    lookup = Lookup(knob="age", edges=(40.0,), tables=(T2, t3))
    with pytest.raises(ValidationError, match="3 coordinates, not 2"):
        MultivariateNormal(names=("A", "B"), by=lookup)


def test_a_table_is_a_covariance() -> None:
    with pytest.raises(ValidationError, match="dimension"):
        MvnTable(mean=(1.0, 2.0, 3.0), covariance=((1.0, 0.0), (0.0, 1.0)))
    with pytest.raises(ValidationError, match="square"):
        MvnTable(mean=(1.0, 2.0), covariance=((1.0, 0.0), (0.0,)))
    with pytest.raises(ValidationError, match="symmetric"):
        MvnTable(mean=(1.0, 2.0), covariance=((1.0, 0.5), (0.5000001, 1.0)))


def test_a_lookup_has_a_table_per_class() -> None:
    Lookup(knob="age", edges=(40.0, 65.0), tables=(T2, T2, T2))
    with pytest.raises(ValidationError):
        Lookup(knob="age", edges=(40.0, 65.0), tables=(T2, T2))
    for edges in ((65.0, 40.0), (40.0, 40.0)):
        with pytest.raises(ValidationError):
            Lookup(knob="age", edges=edges, tables=(T2, T2, T2))


def test_a_measured_value_has_a_positive_cv() -> None:
    with pytest.raises(ValidationError):
        Measured(name="LIVVOLKG", value="liver_volume / bw", cv=0.0)
    assert Measured(name="LIVVOLKG", value="liver_volume / bw", cv=0.05).cv == 0.05


def test_reserved_names_are_refused() -> None:
    for name in ("known_bw", "score_0"):
        with pytest.raises(ValidationError, match="reserved"):
            Normal(name=name, mean=1.0, sd=1.0)
        with pytest.raises(ValidationError, match="reserved"):
            Measured(name=name, value="bw", cv=0.1)


def test_dir_of_the_package_lists_its_lazy_names() -> None:
    import sbmlsim.population

    assert dir(sbmlsim.population) == sorted(sbmlsim.population.__all__)
