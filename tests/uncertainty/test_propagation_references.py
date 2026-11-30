"""The references of the relative distributions of a propagation.

The draws of a propagation are inputs of its scans: the references of a
relative distribution are read with the engine core
(`sbmlsim.simulation.sampling.references`), once per scenario and not per
block, and not at all without a relative distribution.
"""

from typing import Any

import numpy as np
import pytest

from sbmlsim import Q
from sbmlsim.simulation import PK, Change, Simulation
from sbmlsim.simulation.sampling import LogNormal
from sbmlsim.simulator import Simulator
from sbmlsim.uncertainty import Uncertain, UncertaintyModel, propagate
from tests.simulator.models import sbml_pk

OBSERVABLES = [PK("pk", "[C]", dose="PODOSE", route="oral")]
OUTPUTS = ["pk.cmax", "pk.auc_last"]


def _simulation(volume: float = 10.0) -> Simulation:
    return Simulation(
        end=48,
        times=np.linspace(0, 48, 481).tolist(),
        preinit_changes={"V": volume},
        changes=[Change(0, {"PODOSE": Uncertain(Q(100, "mg"), cv=0.1)})],
    )


def test_propagate_reads_the_references_once_per_scenario(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The references are read once per scenario, not per block."""
    from sbmlsim.uncertainty import propagation

    calls: list[str] = []
    read = propagation.references

    def counted(model: Any, targets: Any, simulation: Any) -> Any:
        calls.append(model.engine)
        return read(model, targets, simulation)

    monkeypatch.setattr(propagation, "references", counted)
    result = propagate(
        sbml_pk(),
        {"light": _simulation(), "heavy": _simulation(volume=14.0)},
        # a relative distribution, whose references are read with the engine core
        UncertaintyModel(parameters={"ke": LogNormal(cv=0.2)}),
        OBSERVABLES,
        outputs=OUTPUTS,
        n=256,
        seed=3,
        simulator=Simulator(n_workers=1),
    )
    assert len(result.scenarios) == 2
    assert calls == ["core"] * 2


def test_propagate_without_relative_distributions_reads_no_reference(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Without a relative distribution no reference is read."""
    from sbmlsim.uncertainty import propagation

    def refuse(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("a reference was read")

    monkeypatch.setattr(propagation, "references", refuse)
    result = propagate(
        sbml_pk(),
        _simulation(),
        UncertaintyModel(parameters={"ke": Uncertain(0.2, cv=0.2)}),
        OBSERVABLES,
        outputs=OUTPUTS,
        n=16,
        seed=3,
        simulator=Simulator(n_workers=1),
    )
    assert result.summary(OUTPUTS)["n_failed"].eq(0).all()
