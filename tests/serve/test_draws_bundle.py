"""The recipe of a bundle of a model with draws draws what the service draws, by its bits.

The draws toy (`tests.serve.draws_toy`) declares a seed on every part of its
page. A page runs the recipe of a part with one request per point, whose seed
is the child seed of the index of the point in the run of the service
(`child_seed`): the point `i` of a grid, the draw `g * draws + d` of the band
of the point `g` of a grid, the patient `i` of a population and the point `i`
of the scan of the task of a live figure, the point 0 the seed itself. Every
run of the recipe here is compared with the answer of the service to the
same request by its bits.
"""

import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sbmlsim.serve.export import build_bundle, write_bundle
from sbmlsim.serve.runner import ModelRegistry
from sbmlsim.simulation import Scan
from sbmlsim.simulation.definition import child_seed
from sbmlsim.simulator import Simulator
from tests.serve.draws_toy import (
    GRID_MUS,
    GRID_SEED,
    GRID_X0S,
    MODEL_PATH,
    PROJECT,
    SCAN_SEED,
    SEED,
    Decay,
)
from tests.serve.recipes import (
    bundle_model,
    engine_run,
    run_population_recipe,
)

#: the route of the model of the toy
ROUTE = "/api/models/draws"


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return ModelRegistry.of_projects({"draws": PROJECT})


@pytest.fixture(scope="module")
def exported(registry: ModelRegistry, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The directory of the bundle of the toy."""
    return write_bundle(
        build_bundle(registry, "draws"), tmp_path_factory.mktemp("bundle")
    )


@pytest.fixture(scope="module")
def bundle(registry: ModelRegistry) -> dict[str, Any]:
    return dict(build_bundle(registry, "draws").content)


@pytest.fixture(scope="module")
def client(registry: ModelRegistry) -> Any:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from sbmlsim.serve.app import create_app

    with TestClient(create_app(registry)) as client:
        yield client


def _answers(bundle: dict[str, Any]) -> dict[str, Any]:
    return bundle["answers"][bundle["variant"]]


def _served(client: Any, route: str, body: dict[str, Any]) -> dict[str, Any]:
    response = client.post(f"{ROUTE}/{route}/simulate", json=body)
    assert response.status_code == 200, response.text
    return response.json()


def _bits(values: Any) -> np.ndarray:
    """The bits of the doubles of values, `null` a NaN."""
    array = np.asarray(
        [np.nan if value is None else value for value in values], dtype=float
    )
    return array.view(np.uint64)


def test_every_part_of_the_bundle_carries_its_seed(bundle: dict[str, Any]) -> None:
    answers = _answers(bundle)
    assert answers["panels"]["decay"]["run"]["seed"] == SEED
    assert answers["panels"]["decay_big"]["run"]["seed"] == 2**64 - 1
    assert answers["populations"]["patients"]["run"]["seed"] == 13
    assert answers["figures"]["timecourse"]["runs"]["task_decay"]["seed"] == SEED
    assert {
        key: run["seed"] for key, run in answers["figures"]["scan"]["runs"].items()
    } == {f"task_scan[{i}]": child_seed(SCAN_SEED, i) for i in range(3)}


@pytest.mark.parametrize("panel", ["decay", "decay_big"])
def test_the_points_of_a_grid_draw_from_the_child_seeds(
    panel: str, bundle: dict[str, Any], exported: Path, client: Any
) -> None:
    """The point `i` of a grid draws from `child_seed(seed, i)`, a state alone from the seed."""
    run = _answers(bundle)["panels"][panel]["run"]
    model = bundle_model(exported, bundle, run)
    seed = run["seed"]

    served = _served(client, f"panels/{panel}", {"grid": {"x0": 3}})
    points = [0.5, 1.25, 2.0]
    rows = served["curves"]["x"]
    assert len(rows) == len(points)
    for i, x0 in enumerate(points):
        recipe = engine_run(model, run, {"x0": x0}, child_seed(seed, i))
        assert recipe is not None
        np.testing.assert_array_equal(_bits(rows[i]), _bits(recipe.curves["x"]))

    alone = _served(client, f"panels/{panel}", {"values": {"x0": 2.0}})
    recipe = engine_run(model, run, {"x0": 2.0}, seed)
    assert recipe is not None
    np.testing.assert_array_equal(
        _bits(alone["curves"]["x"][0]), _bits(recipe.curves["x"])
    )
    # the state alone draws from the seed, the same state in a grid from its child
    assert alone["curves"]["x"][0] != rows[2]


def test_the_draws_of_a_band_draw_from_the_child_seeds(
    bundle: dict[str, Any], exported: Path, client: Any
) -> None:
    """The draw `d` of the band of a state draws from `child_seed(seed, d)`."""
    run = _answers(bundle)["panels"]["decay"]["run"]
    model = bundle_model(exported, bundle, run)
    uncertainty = run["uncertainty"]
    served = _served(client, "panels/decay", {"values": {}, "draws": 2})
    curves = served["uncertainty"]["curves"]["x"]
    for d, vector in enumerate(uncertainty["draws"][:2]):
        drawn = {
            **run,
            "preinit": [
                *run["preinit"],
                *(
                    [parameter, value]
                    for parameter, value in zip(
                        uncertainty["parameters"], vector, strict=True
                    )
                ),
            ],
        }
        recipe = engine_run(model, drawn, {"x0": 1.0}, child_seed(SEED, d))
        assert recipe is not None
        np.testing.assert_array_equal(_bits(curves[d]), _bits(recipe.curves["x"]))


def test_the_band_of_a_grid_draws_from_the_child_seeds_of_its_points(
    bundle: dict[str, Any], exported: Path, client: Any
) -> None:
    """The draw `d` of the point `g` of a grid draws from `child_seed(seed, g * draws + d)`."""
    from sbmlsim.plot.points import nan_quantile

    run = _answers(bundle)["panels"]["decay"]["run"]
    model = bundle_model(exported, bundle, run)
    uncertainty = run["uncertainty"]
    points, draws = [0.5, 2.0], 4
    served = _served(client, "panels/decay", {"grid": {"x0": points}, "draws": draws})
    level = uncertainty["level"]
    for g, x0 in enumerate(points):
        rows = []
        for d, vector in enumerate(uncertainty["draws"][:draws]):
            drawn = {
                **run,
                "preinit": [
                    *run["preinit"],
                    *(
                        [parameter, value]
                        for parameter, value in zip(
                            uncertainty["parameters"], vector, strict=True
                        )
                    ),
                ],
            }
            recipe = engine_run(
                model, drawn, {"x0": x0}, child_seed(SEED, g * draws + d)
            )
            assert recipe is not None
            rows.append(recipe.curves["x"])
        over = np.moveaxis(np.asarray(rows, dtype=float), 0, -1)
        band = served["uncertainty"]["band"]["x"][g]
        for key, quantile in (("low", (1 - level) / 2), ("high", (1 + level) / 2)):
            np.testing.assert_array_equal(
                _bits(band[key]), _bits(nan_quantile(over, quantile))
            )


def test_the_patients_of_a_population_draw_from_the_child_seeds(
    bundle: dict[str, Any], exported: Path, client: Any
) -> None:
    """The patient `i` draws from `child_seed(seed, i)`, its scalars by their bits."""
    for scan in (0.5, 1.5):
        served = _served(client, "populations/patients", {"values": {}, "scan": scan})
        recipe = run_population_recipe(bundle, exported, "patients", {}, scan)
        assert served["status"]["failed"] == recipe["failed"] == []
        for scalar, values in served["scalars"].items():
            np.testing.assert_array_equal(
                _bits(values), _bits(recipe["scalars"][scalar])
            )


@pytest.mark.parametrize("figure", ["timecourse", "scan"])
def test_the_simulations_of_a_live_figure_draw_what_the_experiment_draws(
    figure: str, bundle: dict[str, Any], exported: Path, client: Any
) -> None:
    """A simulation of a live figure draws from the seed of its point of the experiment."""
    answer = _answers(bundle)["figures"][figure]
    served = _served(client, f"figures/{figure}", {"values": {}})
    assert served["status"]["failed"] == []
    for element in served["elements"].values():
        run = answer["runs"][element["simulation"]]
        recipe = engine_run(bundle_model(exported, bundle, run), run, {}, run["seed"])
        assert recipe is not None
        np.testing.assert_array_equal(_bits(element["y"]), _bits(recipe.curves["x"]))


def test_a_live_figure_of_a_scan_of_two_dimensions_draws_what_the_simulator_draws(
    client: Any,
) -> None:
    """The point `(i, j)` of a scan of two dimensions draws as it does in the scan.

    The service runs every simulation of a live figure alone, from the seed of
    its point of the scan (`child_seed(seed, flat)`, the flat index in C order),
    which the simulator draws the whole scan from.
    """
    scan = Decay().simulations()["sim_grid"]
    assert isinstance(scan, Scan)
    assert scan.seed == GRID_SEED
    result = Simulator().run(Simulator().load(MODEL_PATH), scan)
    # the drawn rate of every point, constant over the time of its simulation
    k = result.ds["k"].isel(_point=0).transpose("dim_start", "dim_mu").values
    served = _served(client, "figures/grid", {"values": {}})
    assert served["status"]["failed"] == []
    shape = (len(GRID_X0S), len(GRID_MUS))
    seen = set()
    for element in served["elements"].values():
        flat = int(element["simulation"].removeprefix("task_grid[").rstrip("]"))
        i, j = np.unravel_index(flat, shape)
        # `x = x0 * exp(-k * t)`: the rate the curve decays at is the drawn one
        t, y = element["x"][-1], element["y"][-1]
        rate = -math.log(y / GRID_X0S[i]) / t
        np.testing.assert_allclose(rate, k[i, j], rtol=1e-6)
        seen.add(flat)
    assert seen == set(range(len(GRID_X0S) * len(GRID_MUS)))
    # the draws of the points differ, so a point of another seed is told apart
    assert len({round(value, 6) for value in k.ravel().tolist()}) == k.size
