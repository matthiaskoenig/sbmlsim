"""Logging of the package.

`sbmlsim` follows the convention for libraries: it only gets loggers and logs
to them, it does not configure logging. Handlers, levels and formatting are left
to the application, which keeps the messages of the package under the control of
whoever uses it.

Modules get their logger from the standard library with

```python
import logging

logger = logging.getLogger(__name__)
```

All loggers are therefore below the `sbmlsim` logger, so an application
configures them in one place:

```python
import logging

logging.getLogger("sbmlsim").setLevel(logging.WARNING)
```

For scripts and interactive work the rich formatting of the package can be
enabled explicitly, which is what the examples do:

```python
from sbmlsim import log

log.enable_rich_logging()
```

A warning whose cause a process meets again and again, e.g. the curve of a
panel which every request of the panel resolves, is logged once per process
with `warn_once`.
"""

import logging
import threading
from collections import OrderedDict
from collections.abc import Sequence

from rich.console import Console
from rich.logging import RichHandler

from sbmlsim.console import console as default_console

#: name of the logger all loggers of the package are below
PACKAGE_LOGGER = "sbmlsim"

#: the warnings `warn_once` logged, by the name of the logger and the message,
#: the most recent last; the oldest of more than `_WARNED_MAX` are forgotten
_WARNED: OrderedDict[tuple[str, str], None] = OrderedDict()
_WARNED_LOCK = threading.Lock()
_WARNED_MAX = 4096


def enable_rich_logging(
    level: int = logging.INFO, console: Console | None = None
) -> logging.Logger:
    """Log the messages of the package on a rich console.

    This configures logging and is meant for scripts, examples and interactive
    work. Applications should configure logging themselves instead of calling
    this. Calling it repeatedly replaces the handler instead of adding a second
    one.

    Args:
        level: level from which messages are logged
        console: console to log on, the console of the package by default

    Returns:
        The `sbmlsim` logger.
    """
    logger = logging.getLogger(PACKAGE_LOGGER)

    # remove a handler of an earlier call, logging twice is worse than not at all
    for handler in list(logger.handlers):
        if isinstance(handler, RichHandler):
            logger.removeHandler(handler)

    handler = RichHandler(
        markup=False,
        rich_tracebacks=True,
        show_time=False,
        console=console if console is not None else default_console,
    )
    handler.setFormatter(logging.Formatter(fmt="%(message)s", datefmt="[%X]"))

    logger.addHandler(handler)
    logger.setLevel(level)
    return logger


def some_ids(ids: Sequence[str], n: int = 5) -> str:
    """Get the first ids of a list and how many there are, for a message.

    The ids a message lists can be the elements of a network, which are
    hundreds or thousands.

    Args:
        ids: the ids.
        n: how many of them are listed.

    Returns:
        The ids as a list, followed by the count when there are more than `n`.
    """
    ids = list(ids)
    if len(ids) <= n:
        return str(ids)
    return f"{ids[:n]} ... ({len(ids)} in total)"


def warn_once(logger: logging.Logger, msg: str, *args: object) -> bool:
    """Log a warning once per process and cause.

    The cause of a warning is its logger and its message with the arguments
    in it, so a message names what it warns about, e.g. the fit, the group
    and the curve: the same cause, met again by every request of a service or
    every figure of a run, is logged the first time only, another cause is
    logged on its own. A logger which does not log warnings records nothing,
    so the warning is logged once it does. The causes are the ones of a
    project (its fits, groups, panels and curves), not the values of a
    request; the registry keeps the last `_WARNED_MAX` of them. A pool of
    workers logs a cause once per worker process which meets it.

    Args:
        logger: the logger of the module.
        msg: the message, with `%` placeholders as `logging.Logger.warning`.
        *args: the arguments of the message.

    Returns:
        Whether the warning was logged now.
    """
    if not logger.isEnabledFor(logging.WARNING):
        return False
    # the message as the handlers get it, also of one mapping of arguments
    record = logging.LogRecord(logger.name, logging.WARNING, "", 0, msg, args, None)
    try:
        text = record.getMessage()
    except TypeError, ValueError, KeyError:
        # the handler reports the message which cannot be formatted
        text = f"{msg} {args!r}"
    key = (logger.name, text)
    with _WARNED_LOCK:
        if key in _WARNED:
            _WARNED.move_to_end(key)
            return False
        _WARNED[key] = None
        if len(_WARNED) > _WARNED_MAX:
            _WARNED.popitem(last=False)
    logger.warning(msg, *args, stacklevel=2)
    return True


def forget_warnings() -> None:
    """Forget the warnings `warn_once` logged, so each is logged once more.

    For a test, which expects the warnings of its own causes.
    """
    with _WARNED_LOCK:
        _WARNED.clear()
