"""Tests of the pools of the evaluations of a credibility assessment."""

import os
from typing import Any

import pytest

from sbmlsim import parallel
from sbmlsim.fit import FitSettings
from sbmlsim.fit import pool as pool_module
from sbmlsim.fit.optimization import OptimizationProblem
from sbmlsim.fit.pool import EvaluationPool, map_evaluations


def _opid_and_task(
    problem: OptimizationProblem, state: Any, task: int
) -> tuple[Any, ...]:
    """Get the problem a task was evaluated with, whether it is initialized, the task."""
    return problem.opid, problem.is_initialized, state, task, os.getpid()


def test_an_evaluation_pool_holds_several_problems(
    op_hctz_iv: OptimizationProblem,
    op_hctz_pk: OptimizationProblem,
    fit_settings: FitSettings,
) -> None:
    """The workers receive the problems once and initialize each on its first task."""
    problems = {"iv": (op_hctz_iv, fit_settings), "pk": (op_hctz_pk, fit_settings)}
    with EvaluationPool(problems, 2, warm=False) as pool:
        assert pool.active and pool.keys == ["iv", "pk"]
        for key, opid in (("iv", "hctz_iv"), ("pk", "hctz_pk"), ("iv", "hctz_iv")):
            results = pool.map(key, _opid_and_task, [1, 2, 3], state="shared")
            assert [r[:4] for r in results] == [
                (opid, True, "shared", task) for task in [1, 2, 3]
            ]
            assert all(r[4] != os.getpid() for r in results)
        with pytest.raises(ValueError, match="no problem 'other'"):
            pool.map("other", _opid_and_task, [1])
    assert not pool.active
    with pytest.raises(ValueError, match="no workers"):
        pool.map("iv", _opid_and_task, [1])
    # the problems of the caller are not initialized by the pool
    assert not op_hctz_iv.is_initialized


def test_a_warm_evaluation_pool_initializes_its_problems_at_the_start(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    with EvaluationPool({"iv": (op_hctz_iv, fit_settings)}, 2) as pool:
        results = pool.map("iv", _opid_and_task, [1, 2])
    assert [r[:2] for r in results] == [("hctz_iv", True)] * 2


def test_an_evaluation_pool_of_one_worker_evaluates_in_the_process(
    op_hctz_iv: OptimizationProblem, fit_settings: FitSettings
) -> None:
    op_hctz_iv.initialize(fit_settings)
    pool = EvaluationPool({"iv": (op_hctz_iv, fit_settings)}, 1)
    assert not pool.active
    results = map_evaluations(
        op_hctz_iv, fit_settings, _opid_and_task, [1, 2], 4, "s", pool=pool, key="iv"
    )
    assert [r[:4] for r in results] == [
        ("hctz_iv", True, "s", 1),
        ("hctz_iv", True, "s", 2),
    ]
    assert {r[4] for r in results} == {os.getpid()}


def _module_level_evaluation(problem: Any, state: Any, task: int) -> int:
    """An evaluation which a worker imports."""
    return task


def test_the_pools_of_evaluations_preload_the_modules_of_their_problems(
    op_hctz_pk: OptimizationProblem,
    fit_settings: FitSettings,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The workers of a credibility assessment imported the model package each.

    0.7 s of every worker of the HCTZ model of pkdb_models, which the
    forkserver imports once for all of them.
    """
    calls: list[list[str]] = []
    real = parallel.start_pool

    def start_pool(
        n_workers: int,
        preload: Any = (),
        initializer: Any = None,
        initargs: Any = (),
    ) -> Any:
        calls.append(list(preload))
        return real(1, initializer=initializer, initargs=initargs)

    monkeypatch.setattr(parallel, "start_pool", start_pool)
    modules = pool_module.problem_modules([op_hctz_pk])
    assert "sbmlsim.fit.optimization" in modules
    assert any(m.startswith("examples.hctz_fitting") for m in modules)
    with EvaluationPool({"pk": (op_hctz_pk, fit_settings)}, 2, warm=False):
        pass
    assert map_evaluations(
        op_hctz_pk, fit_settings, _module_level_evaluation, [1, 2], 2
    ) == [1, 2]
    assert calls == [modules, modules]
