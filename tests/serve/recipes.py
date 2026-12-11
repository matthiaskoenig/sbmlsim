"""The recipes of a bundle, run and evaluated as a page runs them.

A page compiles the models of a bundle (`sbmlsim.serve.export`) from the
bundle alone (`bundle_model`: the exported SBML with the settings and the
tolerances of the bundle) and runs the recipe of a run with one request of the
contract `simulation/1` of the engine core per point (`engine_run`): the pre-initialization of the run and of the knobs, the
changes of the run and the forms of the state of the knobs, the steady state
of the run, the output of the run; it delivers the x of an exact output as the
`x` of the run and the x of the steps of the integrator as
`(t + x_shift) * x_factor`. The formulas of the bindings of a live figure are
evaluated on the curves of the runs (`binding_values`), a binding of points
on the row of its time of the run of every point (`point_values`). A
request of a run of a seed carries the seed of its point, the child seed of
its index in the run (`child_seed`). A population is run from its recipe
alone (`run_population_recipe`): every patient one request of its scores, of
the child seed of its index, of the numbers of the knobs and of the flags of
the optional knobs, its scalars the trees of the bundle evaluated on the rows
of all patients by the reference evaluator (`scalar_values`) and multiplied by
their factors.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from sbmlsim.engine import import_core
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.serve.export import CONTRACT
from sbmlsim.simulation.definition import child_seed
from sbmlsim.simulator import Simulator
from sbmlsim.simulator.formula import ScalarScope, scalar_values

#: the functions of a tree, as numpy computes them
_FUNCTIONS = {
    "minimum": np.minimum,
    "maximum": np.maximum,
}


def tree_values(
    tree: Any, columns: Mapping[str, np.ndarray], knobs: Mapping[str, float]
) -> Any:
    """Evaluate the tree of a formula on the columns of a run, row by row."""
    if isinstance(tree, (int, float)):
        return np.float64(tree)
    operator, *operands = tree
    if operator == "sel":
        return np.asarray(columns[operands[0]], dtype=float)
    if operator == "knob":
        return np.float64(knobs[operands[0]])
    if operator == "neg":
        return -tree_values(operands[0], columns, knobs)
    if operator == "fn":
        name, *arguments = operands
        values = [tree_values(one, columns, knobs) for one in arguments]
        function = _FUNCTIONS.get(name) or getattr(np, name)
        with np.errstate(all="ignore"):
            return function(*values)
    a, b = (tree_values(one, columns, knobs) for one in operands)
    with np.errstate(all="ignore"):
        if operator == "^":
            return a**b
        return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[operator]


def binding_values(
    recipe: Mapping[str, Any],
    columns: Mapping[str, np.ndarray],
    knobs: Mapping[str, float],
    rows: int,
) -> np.ndarray:
    """Evaluate a formula of a binding of a bundle, its tree times its factor."""
    values = np.broadcast_to(tree_values(recipe["tree"], columns, knobs), (rows,))
    values = np.asarray(values, dtype=float)
    return values if recipe["factor"] == 1.0 else values * recipe["factor"]


@dataclass(frozen=True)
class RecipeRun:
    """The run of a recipe at a state of its knobs.

    Attributes:
        times: the time of every row in the time unit of the model, with the
            shift of the run.
        x: the delivered x of every row, in the unit of the x of the run.
        curves: every curve of the run, its selection times its factor, then
            its conversion.
    """

    times: np.ndarray
    x: np.ndarray
    curves: dict[str, np.ndarray]


#: the comparisons of a constant of a form, each 1 or 0
_COMPARISONS = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}


def constant_value(value: Any, state: Mapping[str, float]) -> float:
    """Compute a constant of a form at the numbers of the knobs, as a page does.

    A number read as a truth value is true when it is not 0, a comparison and
    the logic are 1 or 0, and `piecewise` is its first value whose condition
    is true, else its last.
    """
    if isinstance(value, (int, float)):
        return float(value)
    operator, *operands = value
    if operator == "knob":
        return float(state[operands[0]])
    if operator == "neg":
        return -constant_value(operands[0], state)
    if operator == "!":
        return 0.0 if constant_value(operands[0], state) != 0.0 else 1.0
    if operator == "piecewise":
        for result, condition in zip(operands[:-1:2], operands[1::2], strict=True):
            if constant_value(condition, state) != 0.0:
                return constant_value(result, state)
        return constant_value(operands[-1], state)
    if operator == "fn":
        return float(tree_values(value, {}, state))
    a, b = (constant_value(one, state) for one in operands)
    if operator in _COMPARISONS:
        return 1.0 if _COMPARISONS[operator](a, b) else 0.0
    if operator == "&&":
        return 1.0 if a != 0.0 and b != 0.0 else 0.0
    if operator == "||":
        return 1.0 if a != 0.0 or b != 0.0 else 0.0
    if operator == "^":
        return float(np.float64(a) ** np.float64(b))
    return {"+": a + b, "-": a - b, "*": a * b, "/": a / b}[operator]


def form_applies(form: Mapping[str, Any], state: Mapping[str, float]) -> bool:
    """Tell whether a form belongs to a state: its `at` and its condition `when`."""
    if not all(state[k] == v for k, v in form["at"].items()):
        return False
    when = form.get("when")
    return when is None or constant_value(when, state) != 0.0


def bundle_model(
    directory: Path, bundle: Mapping[str, Any], run: Mapping[str, Any]
) -> SBMLModel:
    """Load the model of a run of a bundle as a page compiles it: from the bundle alone.

    The exported SBML of the model of the run is loaded in the engine core with
    the settings of the integrator of the model of the bundle and the absolute
    tolerance of every state it carries, whose tolerances are checked against
    them, so the request of a point carries the settings of the bundle.

    Args:
        directory: the directory of the bundle.
        bundle: the content of its `bundle.json`.
        run: the recipe of the run.

    Returns:
        The loaded model.
    """
    # a reader of another contract would run every form of a piecewise at once
    assert bundle["contract"] == CONTRACT
    model_of = bundle["models"][run["model"]]
    settings = model_of["settings"]
    scalar = settings["absolute_tolerance"]["scalar"]
    simulator = Simulator(
        n_workers=1,
        relative_tolerance=settings["relative_tolerance"],
        absolute_tolerance=AbsoluteTolerance(
            amount=scalar,
            concentration=scalar,
            other=scalar,
            ids=model_of["absolute_tolerances"],
        ),
        maximum_num_steps=settings["maximum_num_steps"],
        maximum_time_step=settings["maximum_time_step"],
        initial_time_step=settings["initial_time_step"],
        stiff=settings["stiff"],
    )
    model = simulator.load(directory / model_of["sbml"])
    assert isinstance(model, SBMLModel)
    frame = model.tolerances()
    tolerances = dict(zip(frame["sid"], frame["absolute_tolerance"], strict=True))
    assert tolerances == model_of["absolute_tolerances"]
    return model


def engine_run(
    model: SBMLModel,
    run: Mapping[str, Any],
    state: Mapping[str, float],
    seed: int | None = None,
) -> RecipeRun | None:
    """Run a recipe at a state of its knobs with one request of the engine core.

    The request is the one a page sends: the pre-initialization of the run and
    of the knobs, the changes of the run and the forms of the state, the
    steady state of the run (`{preinit: [], ...steady_state}`, `null` for
    none) and the output of the run; the rows of a time of a change of another
    state are the one row of that time twice, and a curve is its selection
    times its factor, then its conversion. The time of a row is the time of
    the engine plus the `x_shift` of the run, and its x that time times the
    `x_factor` of the run for the steps of the integrator, else the `x` of
    the run.

    Args:
        model: the loaded model of the run, see `bundle_model`.
        run: the recipe of the run.
        state: the number of every knob.
        seed: the seed of the request, the `seed` of the run or a child seed
            of it, `None` for none.

    Returns:
        The run, `None` for a request whose integration fails, e.g. a
        condition without a steady state, which a page answers as a failed
        point.
    """
    preinit = dict(run["preinit"])
    for knob_id, spec in run["knobs"].items():
        if spec["target"] is not None:
            value = state[knob_id] * spec["factor"]
            preinit[spec["target"]] = (
                value if not spec["offset"] else value + spec["offset"]
            )
        if spec["parameter"] is not None:
            preinit[spec["parameter"]] = state[knob_id]
    timed: dict[float, dict[str, Any]] = {}

    def at(time: float) -> dict[str, Any]:
        return timed.setdefault(time, {"time": time, "values": [], "forms": []})

    for time, target, value in run["changes"]:
        at(time)["values"].append([target, value])
    every = {time for time, _, _ in run["changes"]}
    active: set[float] = set(every)
    for form in run.get("forms", []):
        every.add(form["time"])
        if form_applies(form, state):
            active.add(form["time"])
            at(form["time"])["forms"].append(
                {
                    "target": form["target"],
                    "constant": constant_value(form["constant"], state),
                    "terms": [[s, constant_value(f, state)] for s, f in form["terms"]],
                }
            )
    start = run["start"]
    if run["output"] == "steps":
        output: Any = "integrator_steps"
        times = None
    elif run["output"] == "times":
        times = list(run["times"])
        output = {"times": times}
    else:
        grid = np.linspace(start, run["end"], run["points"] + 1).tolist()
        times = sorted({*grid, *(t for t in every if t > start)})
        output = {"times": times}
    steady = run["steady_state"]
    selections = ["time", *sorted({c["selection"] for c in run["curves"].values()})]
    request = {
        "contract": "simulation/1",
        "start": start,
        "end": run["end"],
        "output": output,
        "preinit": sorted(preinit.items()),
        "changes": [timed[t] for t in sorted(timed)],
        "steady_state": None if steady is None else {"preinit": [], **steady},
        "selections": selections,
        "settings": model.request_settings(),
        **({} if seed is None else {"seed": seed}),
    }
    try:
        out = model.instance().simulate(request)
    except import_core().IntegrationError:
        # the failure of a point, as a page answers it
        return None
    values = np.asarray(out.values, dtype=float)
    columns = list(out.columns)
    rows = list(range(values.shape[0]))
    if times is not None:
        doubled = {t for t in every if t > start and t in times}
        rows, r = [], 0
        for time in times:
            if time in doubled and time not in active:
                rows += [r, r]
                r += 1
            elif time in doubled:
                rows += [r, r + 1]
                r += 2
            else:
                rows.append(r)
                r += 1
        assert r == values.shape[0]
    shift = run["x_shift"]
    engine_times = values[rows, columns.index("time")]
    shifted = engine_times + shift if shift != 0.0 else engine_times
    if run["x"] is None:
        factor = run["x_factor"]
        x = shifted * factor if factor != 1.0 else shifted
    else:
        x = np.asarray(run["x"], dtype=float)
    curves = {}
    for curve_id, spec in run["curves"].items():
        column = values[rows, columns.index(spec["selection"])] * spec["factor"]
        conversion = spec.get("conversion")
        if conversion is not None:
            column = column * conversion["factor"]
            if conversion["offset"] != 0.0:
                column = column + conversion["offset"]
        curves[curve_id] = column
    return RecipeRun(times=shifted, x=x, curves=curves)


def engine_curves(
    model: SBMLModel, run: Mapping[str, Any], state: Mapping[str, float]
) -> dict[str, np.ndarray]:
    """Get the curves of a recipe at a state of its knobs, see `engine_run`."""
    result = engine_run(model, run, state)
    assert result is not None
    return result.curves


def point_values(
    binding: Mapping[str, Any],
    runs: Mapping[str, RecipeRun | None],
    recipes: Mapping[str, Any],
    state: Mapping[str, float],
) -> tuple[list[float | None], list[float | None]]:
    """Evaluate a binding of points on the row of its time of the run of every point.

    The row of a point is the last row of its run whose time, in the time unit
    of the model with the shift of the run, is the `at` of the binding; the x
    and the y of the point are the formulas of the binding evaluated on that
    row alone, `None` for a point whose run failed or has no such row and for
    a value which is not finite.

    Args:
        binding: the binding of the declaration of the live figure.
        runs: the run of every point by its key, `None` for a failed one.
        recipes: the formulas of the binding of the bundle, `x` and `y`.
        state: the number of every knob.

    Returns:
        The x and the y of every point, in the order of the points.
    """
    xs: list[float | None] = []
    ys: list[float | None] = []
    for key in binding["points"]:
        run = runs[key]
        rows = [] if run is None else np.flatnonzero(run.times == binding["at"])
        if run is None or not len(rows):
            xs.append(None)
            ys.append(None)
            continue
        row = int(rows[-1])
        columns = {name: values[row : row + 1] for name, values in run.curves.items()}
        for out, name in ((xs, "x"), (ys, "y")):
            value = float(binding_values(recipes[name], columns, state, 1)[0])
            out.append(value if np.isfinite(value) else None)
    return xs, ys


def run_population_recipe(
    bundle: Mapping[str, Any],
    directory: Path,
    population_id: str,
    values: Mapping[str, float | None],
    scan: float,
    query: str = "",
) -> dict[str, Any]:
    """Run a population at one value of its scan from the recipe of a bundle alone.

    The state of the knobs is the one of the service: the knob of the scan at
    `scan`, a knob of `values` at its value and every other knob, an unknown
    optional knob among them, at the default of its declaration; the flag of
    an optional knob is 1 for a knob of a value and 0 else. Every patient is
    one request of the engine core (`engine_run`) with its scores and the
    flags added to the pre-initialization of the run; a patient whose
    integration fails is `NaN` in every curve. The draws are the first row of
    their curves, and the scalars the trees of the recipe evaluated in their
    order on the rows of all patients (`scalar_values`), an earlier scalar
    read in its derived unit, each delivered times its factor; the scalars
    and draws of a failed patient are `NaN`.

    Args:
        bundle: the content of the `bundle.json` of the bundle.
        directory: the directory of the bundle.
        population_id: the id of the population panel.
        values: the value of a knob by its id, `None` for an unknown one.
        scan: the value of the knob of the scan.
        query: the variant of the query, empty for none, which the bundle
            answers from its `variant`.

    Returns:
        `scalars` and `draws` (the values of every patient, `None` for one
        which is not finite), `failed` (the indices of the failed patients)
        and `units` (the unit of every scalar), as the service answers them,
        and the `rows` the scalars read: `times`, the time of every row (a
        time of a change after the start twice), and `curves`, every curve
        `(patients, rows)` in the units of the model.
    """
    answer = bundle["answers"][query or bundle["variant"]]["populations"][population_id]
    run = answer["run"]
    axes = answer["declaration"]["axes"]
    model = bundle_model(directory, bundle, run)
    axis = run["scan"]["knob"]
    state: dict[str, float] = {}
    for knob in axes:
        given = values.get(knob["id"])
        state[knob["id"]] = float(
            scan if knob["id"] == axis else knob["default"] if given is None else given
        )
    known = {
        knob_id: 0.0 if values.get(knob_id) is None else 1.0 for knob_id in run["known"]
    }
    flags = [[parameter, known[knob_id]] for knob_id, parameter in run["known"].items()]
    parameters = run["scores"]["parameters"]
    scores = np.asarray(run["scores"]["values"], dtype=float)
    start = run["start"]
    changed = {time for time, _, _ in run["changes"]}
    changed |= {form["time"] for form in run.get("forms", [])}
    times = np.asarray(
        [
            time
            for time in run["times"]
            for _ in range(2 if time > start and time in changed else 1)
        ],
        dtype=float,
    )
    rows: dict[str, list[np.ndarray]] = {curve: [] for curve in run["curves"]}
    failed: list[int] = []
    for k, patient in enumerate(scores):
        preinit = [
            *run["preinit"],
            *flags,
            *([p, float(v)] for p, v in zip(parameters, patient, strict=True)),
        ]
        # the patient `k` draws from the child seed `k` of the seed of the run
        seed = run.get("seed")
        result = engine_run(
            model,
            {**run, "preinit": preinit},
            state,
            None if seed is None else child_seed(seed, k),
        )
        if result is None:
            failed.append(k)
        for curve in run["curves"]:
            rows[curve].append(
                np.full(times.size, np.nan)
                if result is None
                else np.asarray(result.curves[curve], dtype=float)
            )
    curves = {curve: np.vstack(one) for curve, one in rows.items()}
    draws = {
        name: np.array(curves[selection][:, 0], dtype=float)
        for name, selection in run["draws"].items()
    }
    derived: dict[str, np.ndarray] = {}
    delivered: dict[str, np.ndarray] = {}
    for spec in run["scalars"]:
        scope = ScalarScope(
            times=times,
            curves=curves,
            knobs=state,
            known=known,
            draws=draws,
            scalars=derived,
        )
        derived[spec["id"]] = numbers = scalar_values(spec["tree"], scope)
        factor = spec["factor"]
        delivered[spec["id"]] = numbers * factor if factor != 1.0 else numbers
    for one in (*delivered.values(), *draws.values()):
        one[failed] = np.nan

    def finite(values: np.ndarray) -> list[float | None]:
        return [float(v) if np.isfinite(v) else None for v in values]

    return {
        "scalars": {name: finite(one) for name, one in delivered.items()},
        "draws": {name: finite(one) for name, one in draws.items()},
        "failed": failed,
        "units": {spec["id"]: spec["unit"] for spec in run["scalars"]},
        "rows": {"times": times, "curves": curves},
    }
