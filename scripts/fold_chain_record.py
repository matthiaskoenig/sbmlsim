"""Write the record of the results of the folds of the engine core.

`tests/data/fold_chain_record.json` holds the results of the cases of
`tests/simulator/test_fold_chain.py` (the columns and the values of every
row), which the test compares the chain of the fold with: the record was
written by sbmlsim 0.59.7, whose fold integrated the plan from its start
after its segments, so a result of the chain which is not the one before it
fails. Write it again only for a change of the cases, or of the engine which
moves their numbers on purpose.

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
