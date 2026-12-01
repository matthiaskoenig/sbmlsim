"""Write the record of the results of the folds of the engine core.

`tests/data/fold_chain_record.json` holds the results of the cases of
`tests/simulator/test_fold_chain.py` (the columns and the values of every
row), which the test compares the chain of the fold with. `record` writes
the result from the start: no chain and no segment which resumes, every
segment of a fold integrated from the start of the plan, so the record never
holds what a chain or a resume gives. Its first twelve cases are bitwise the
results sbmlsim 0.59.7 wrote; the cases of a species which stores its
concentration with two formulas are not, since 0.59.7 resumed their second
segment one unit in the last place off. Write it again only for a change of
the cases, or of the engine which moves their numbers on purpose.

```bash
uv run --no-sync python scripts/fold_chain_record.py
```
"""

import json
import sys
from collections.abc import Sequence
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv: Sequence[str] | None = None) -> int:
    """Write the record and name it.

    Args:
        argv: the arguments of the command line, none.

    Returns:
        The exit code, 0.
    """
    del argv
    sys.path.insert(0, str(ROOT))
    from tests.simulator.test_fold_chain import RECORD, record

    RECORD.write_text(json.dumps(record()) + "\n", encoding="utf-8")
    print(RECORD)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
