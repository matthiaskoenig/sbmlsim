"""Exercise PEtab evaluation and exchange without external bindings."""

import subprocess
import sys
from pathlib import Path


def test_native_petab_without_python_bindings(tmp_path: Path) -> None:
    """Start with no cached imports, as in an installation without extras."""
    example = (
        Path(__file__).parents[2]
        / "examples"
        / "petab"
        / "Perelson_Science1996"
        / "problem.yaml"
    )
    script = """
import math
import sys
from pathlib import Path

for module in ("libsbml", "petab", "petab_sciml", "sbmlmath"):
    sys.modules[module] = None

from sbmlsim.fit import petab_v2

path = Path(sys.argv[1])
problem = petab_v2.read_problem(path)
llh = petab_v2.core.evaluate(problem).llh
assert math.isclose(llh, -432.03855, rel_tol=1e-6), llh
assert math.isclose(petab_v2.log_likelihood(path), llh)

fit, settings = petab_v2.from_petab(path)
written = petab_v2.to_petab(fit, Path(sys.argv[2]), settings=settings)
restored, _ = petab_v2.from_petab(written)
assert [p.pid for p in restored.parameters] == [p.pid for p in fit.parameters]
assert math.isclose(petab_v2.log_likelihood(written), llh, rel_tol=1e-6)
"""
    subprocess.run(
        [sys.executable, "-c", script, str(example), str(tmp_path)], check=True
    )


def test_formulas_survive_symbolic_edits() -> None:
    """PEtab operators and double precision survive symbol substitution."""
    from sbmlsim.fit.petab_v2._authoring import petab_math_str, sympify_petab

    for source in (
        "piecewise(abs(x), x > 0, 0)",
        "min(x, max(y, z))",
        "arcsin(x)",
        "x^2 + 1.0000000000000002",
        "piecewise(a, x == y && y != z, b)",
    ):
        expression = sympify_petab(source).subs(sympify_petab("x"), sympify_petab("k"))
        text = petab_math_str(expression)
        assert sympify_petab(text).doit() == expression.doit(), text
