"""The formulas of the bindings of a live figure of a bundle, evaluated as a page does."""

from collections.abc import Mapping
from typing import Any

import numpy as np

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
