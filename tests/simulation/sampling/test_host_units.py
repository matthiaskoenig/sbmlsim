"""The units sbmlsim defines reach the sampling of sbmlsim-core.

A unit of `define_unit` (the international unit of a substance) and a unit
definition of a model whose factor is no prefix (`UnitsInformation._define`)
are units of pint which the registry of sbmlsim-core has not; the calls of the
distributions, the designs and a scan carry them, so their quantities convert
as pint converted them in sbmlsim 0.56.
"""

from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.simulation import Change, Dimension, Formula, Scan, Simulation
from sbmlsim.simulation.sampling import LogNormal, Normal, Truncated, lhs, random
from sbmlsim.simulator import Simulator
from sbmlsim.units import Quantity, define_unit, host_units
from tests.simulator.models import sbml

#: a model with a unit of the factor 7.3 of a second, which is no prefix
WEIRD = """
model weird_units
  unit weird = 7.3 second
  k = 2 weird; k has weird
  x = 0
  x' = k * 1e-3
end
"""


def _quantity(values: Any) -> Quantity:
    """Get values which are a quantity."""
    assert isinstance(values, Quantity)
    return values


@pytest.fixture(scope="module")
def iu() -> str:
    """Define the international unit of a substance of the tests."""
    return define_unit("IU_sbmlsim_test_sampling = 0.6 * microgram")


def test_a_distribution_of_a_unit_of_define_unit(iu: str) -> None:
    normal = Normal(Q(1.0, iu), Q(100.0, f"milli{iu}"))
    values = _quantity(normal.ppf([0.5, 0.975]))
    assert str(values.units) == iu
    np.testing.assert_allclose(values.magnitude, [1.0, 1.0 + 0.1 * 1.959963984540054])
    assert normal.cdf(Q([1.0], iu)).tolist() == [0.5]
    assert normal.cdf(Q([1000.0], f"milli{iu}")).tolist() == [0.5]
    # a truncation bound in another unit of the host
    truncated = Truncated(normal, lower=Q(900.0, f"milli{iu}"))
    lowest = _quantity(truncated.ppf(np.linspace(0.0, 1.0, 11))).magnitude.min()
    assert lowest >= 0.9 - 1e-12


@pytest.mark.parametrize("design", [random, lhs])
def test_a_design_of_a_unit_of_define_unit(iu: str, design: Callable[..., Any]) -> None:
    normal = Normal(Q(1.0, iu), Q(100.0, f"milli{iu}"))
    dimension = design({"a": normal}, 16, seed=1)
    assert str(dimension.values["a"].units) == iu
    assert np.isfinite(dimension.values["a"].magnitude).all()


def test_a_unit_definition_of_a_model_is_a_unit_of_the_host() -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml(WEIRD))
    unit = model.uinfo["k"]
    assert unit in host_units(unit)
    distribution = Truncated(LogNormal(cv=0.5), lower=Q(14.0, "s"))
    reference = Q(2.0, unit)
    # the lower bound is 14 s, 14 / 7.3 of the unit of the model
    values = _quantity(distribution.ppf(np.linspace(0.0, 1.0, 11), reference))
    assert str(values.units) == unit
    assert values.magnitude.min() == pytest.approx(14.0 / 7.3, rel=1e-12)
    design = random({"k": distribution}, 6, seed=1, model=model)
    k = design.values["k"]
    assert str(k.units) == unit
    assert (k.magnitude >= 14.0 / 7.3 - 1e-12).all()
    # a scan of the design converts with the unit of the model as well
    result = simulator.run(model, Scan(Simulation(end=1.0, steps=2), [design]))
    np.testing.assert_allclose(
        result.ds["x"].values[:, -1], k.magnitude * 1e-3, rtol=1e-6
    )


#: a model which defines the millimetre of mercury of pint again, rounded to
#: eight digits (the `133.32239 N/m^2` of the models of pkdb_models)
PRESSURE = """
model pressure
  unit mmHg = 133.32239 kilogram / (metre * second^2)
  P = 50 mmHg; P has mmHg
  x = 0
  x' = P * 1e-3
end
"""


def test_a_unit_of_pint_which_a_model_defines_again_is_no_unit_of_the_host() -> None:
    simulator = Simulator(n_workers=1)
    model = simulator.load(sbml(PRESSURE))
    # the unit of the model is the one of pint, which sbmlsim converts with
    assert model.uinfo["P"] == "mmHg"
    assert host_units("mmHg") == {}
    scan = Scan(
        Simulation(end=1.0, changes=[Change(0.5, {"P": Q(12.0, "kPa")})]),
        [Dimension("d", values={"P": Q([12.0, 13.0], "kPa")}, at=0.5)],
    )
    # a request which names the unit converts with the unit of pint, which
    # the registry of sbmlsim-core has as well
    result = simulator.run(
        model,
        scan,
        observables=[Formula("pmax", "max(P)", unit="mmHg")],
        time=[0.0, 1.0],
    )
    np.testing.assert_allclose(
        result.ds["pmax"].values,
        [Q(12.0, "kPa").m_as("mmHg"), Q(13.0, "kPa").m_as("mmHg")],
        rtol=1e-12,
    )


def test_a_unit_of_pint_defined_again_by_define_unit_is_no_unit_of_the_host() -> None:
    assert define_unit("mmHg = 133.322387415 * pascal") == "mmHg"
    assert host_units("mmHg") == {}
    with pytest.raises(ValueError, match="defined as"):
        define_unit("mmHg = 133.4 * pascal")
