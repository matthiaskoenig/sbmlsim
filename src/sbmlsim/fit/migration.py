"""Rewrite the stored records of fits to the schema of this version.

The readers of the records of a fit read the schema of this version only: a
field which an older version did not write is refused naming the field
(`FitSettings.from_dict`, `OptimizationResult.from_json`,
`ParameterSet.from_dict`, `FisherInformation.from_dict`, `IdentifiabilityResult.from_dict`,
`ParameterPosterior.from_dict`, `FitProvenance.from_dict`). `migrate` rewrites
such records once, writing every field explicitly with the value the readers of
sbmlsim 0.61 inferred for it, so a migrated record means what it meant: the
numbers of a record are not touched and nothing is simulated again.

`migrate(path)` takes a file or a directory, e.g. the record of an adopted fit
(`fits/<fit id>/`) or the out of a fit with its runs; every JSON file below it
is recognized by its fields and rewritten in place when it changes:

- the result of a fit and the file of every run (`optimization_result.json`,
  `<opid>_run_<k>.json`): the settings (see below), `optimizer_of` (`python`
  for a record without, which ran the optimizer of SciPy in python), `units`
  (the units of the parameters for a record without), the provenance (the
  fields of `FitProvenance` with their defaults, e.g. no `fixed_values`), and
  without the names of the engines which left, `engine` of the optimizer
  arguments of a run (the engine core, `core` or `sbmlsim-core`, which
  `optimizer_of` states) and the arguments `engine`, `engine_fit`,
  `engine_profiles` and `jit_optimization` of the provenance, the remote of
  the repository of the provenance in place of its directory (`root` of
  sbmlsim 0.78 and earlier, a path of the machine of the fit, becomes
  `repository`, the URL the caller gives or none), the name of the start of
  the fit in place of its path (`start_name`, a path of sbmlsim 0.79 and
  earlier), and the error groups
  (`error_groups`, none for a result without noise parameters);
- the settings of a fit, `FitSettings.to_dict`: `count_weighting` (`smallest`,
  the rule of sbmlsim 0.59 and earlier, for settings without; a caller who
  knows the fit weighted otherwise gives `count_weighting`), `objective`
  (`least_squares`), `error_model` (none), `data_at_change` (`after`, the
  comparison of sbmlsim 0.8.5 and earlier), `relative_tolerance` (`1e-6`),
  `absolute_tolerance` (`1e-6`, a number of sbmlsim 0.8.4 and earlier as its
  tolerance of every kind, and the fields `ids`, `relative` and
  `scales` of `AbsoluteTolerance.to_dict`), `initial_time_step` (0) and
  `weighting_curves` (none), and without `variable_step_size`, a setting of
  roadrunner which set nothing in sbmlsim-core;
- the profile likelihood (`identifiability.json`, the parts of
  `profiles/<pid>.json`): the settings of the fit as above, `profiles_of`
  (`python`), `incomplete` (none), `duration` (0), the setting `timeout` (no
  limit) and the setting `scan_timeout` of sbmlsim 0.57, which is left out
  when it is no limit; the profiles of a fit which did not converge, whose
  profiles found a better optimum beyond the threshold, get the
  classification `not_converged` and no confidence intervals, where sbmlsim
  0.74 and earlier wrote intervals which collapsed onto the fitted values and
  the classification `identifiable` (#946,
  `IdentifiabilityResult.not_converged`); the costs and values of the
  profiles are kept;
- the Fisher information (`fisher.json`): `alpha` (0.95), `rank_tolerance`,
  `step` (`1e-6`), `jacobian_of` (the central differences), `units`, `scales`
  and `targets` (none), `objective` (`least_squares`) and the decomposition,
  `inverse` and `spectrum`, which `decomposition` computes of the matrix with
  the bits the readers of 0.61 computed it with;
- the Laplace posterior (`posterior.json`): `method` (`laplace`), `n` (0),
  `sigma2` (1), `step` (0) and `problems` (none);
- the parameter sets (`parameters.json` and the parameter set of a profile
  likelihood): `units` (none), `cost` and `provenance` (`None`).

What cannot be migrated is refused with a `MigrationError` naming the file and
the field, before anything is written: a result with noise parameters of an error model
but without its error groups (sbmlsim 0.74 and earlier, whose results do not record the
observables of a group: fit it again), settings without `residual`,
`loss_function`, `weighting_points` or `parameter_scale` (which the readers
of 0.61 read differently, `LOG10` for the problem and `LINEAR` for the record
of an adopted fit), a record which names a count weighting other than the one
the caller gives, a `scan_timeout` of a limit, a run or a provenance of
another engine than the engine core (`roadrunner`, `copasi`, `amici`, which
fitted nothing a record of this version describes) or of the optimizer of
python asked by `engine_fit: false`, and a file which is no JSON.
"""

from __future__ import annotations

import json
import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sbmlsim.atomic import write_text_atomic
from sbmlsim.fit.fisher import (
    CENTRAL_DIFFERENCES,
    DEFAULT_RANK_TOLERANCE,
    DEFAULT_STEP,
    decomposition,
)
from sbmlsim.fit.options import (
    RUN_IN_PYTHON,
    SETTING_NAMES,
    CountWeightingType,
)
from sbmlsim.fit.provenance import remote_url, start_name
from sbmlsim.model.tolerances import AbsoluteTolerance

__all__ = [
    "MigrationError",
    "MigrationResult",
    "migrate",
    "migrate_settings",
]


class MigrationError(ValueError):
    """A record which cannot be rewritten to the schema of this version."""


@dataclass(frozen=True)
class MigrationResult:
    """What a migration rewrote.

    Attributes:
        changed: the files which were rewritten (or would be, `dry_run`).
        unchanged: the files of a fit which had the schema already.
        not_converged: the profile likelihoods, rewritten or not, of a fit
            which did not converge: its profiles found a better optimum beyond
            the threshold, it has no confidence intervals (#946).
    """

    changed: tuple[Path, ...]
    unchanged: tuple[Path, ...]
    not_converged: tuple[Path, ...] = ()


#: the settings which a stored dictionary of an older version may lack, with
#: the value the readers of sbmlsim 0.61 read for it; `count_weighting` is the
#: argument of `migrate`
_SETTING_DEFAULTS: Mapping[str, Any] = {
    "weighting_curves": [],
    "relative_tolerance": 1e-6,
    "absolute_tolerance": 1e-6,
    "initial_time_step": 0.0,
    "data_at_change": "after",
    "objective": "least_squares",
    "error_model": None,
}

#: the settings which the settings of a fit no longer have, left out
_REMOVED_SETTINGS: frozenset[str] = frozenset({"variable_step_size"})

#: the settings which the readers of sbmlsim 0.61 required, or read in two ways
_SETTINGS_REQUIRED: tuple[str, ...] = (
    "residual",
    "parameter_scale",
    "loss_function",
    "weighting_points",
)

#: the fields of `FitProvenance` which a provenance of an older version may
#: lack, with the value the readers of sbmlsim 0.61 read for it
_PROVENANCE_DEFAULTS: Mapping[str, Any] = {
    "arguments": {},
    "seed": None,
    "run_seeds": [],
    "versions": {},
    "git": None,
    "files": {},
    "start_values": {},
    "fixed_values": {},
    "sources": None,
    "draw_seed": None,
}

#: the names of the engine core of the records of a run of sbmlsim 0.58 to
#: 0.62 (`engine` of its optimizer arguments) and of a provenance (`engine`)
_CORE_NAMES: frozenset[str] = frozenset({"core", "sbmlsim-core"})

#: the arguments of a provenance which name a switch of the engines that left
#: sbmlsim, by the values the migration drops; another value is refused
_REMOVED_ARGUMENTS: Mapping[str, frozenset[object] | None] = {
    "engine": frozenset({None, *_CORE_NAMES}),
    "engine_fit": frozenset({None, True}),
    "engine_profiles": frozenset({None, True}),
    "jit_optimization": None,
}

#: the fields of a Fisher information which an older record may lack, with the
#: value the readers of sbmlsim 0.61 read for it; the decomposition is computed
_FISHER_DEFAULTS: Mapping[str, Any] = {
    "alpha": 0.95,
    "rank_tolerance": DEFAULT_RANK_TOLERANCE,
    "step": DEFAULT_STEP,
    "jacobian_of": CENTRAL_DIFFERENCES,
    "units": [],
    "scales": [],
    "targets": [],
    "objective": "least_squares",
    # the noise parameters of the error models, which no fit had before them
    "noise": [],
}

#: the fields of a parameter set (`parameters.json`, the parameter set of a
#: profile likelihood) which an older version may lack
_PARAMETER_SET_DEFAULTS: Mapping[str, Any] = {
    "units": {},
    "cost": None,
    "provenance": None,
}

#: the fields of a Laplace posterior which an older record may lack
_POSTERIOR_DEFAULTS: Mapping[str, Any] = {
    "method": "laplace",
    "n": 0,
    "sigma2": 1.0,
    "step": 0.0,
    "problems": [],
    "noise": [],
}


def migrate(
    path: Path | str,
    *,
    count_weighting: CountWeightingType | str | None = None,
    repository: str | None = None,
    dry_run: bool = False,
) -> MigrationResult:
    """Rewrite the records of a fit to the schema of this version.

    Every JSON file of a fit below `path` (or `path` itself) is read, the
    fields an older version did not write are written with the value its
    readers inferred, see the module, and the file is rewritten atomically
    when it changed, in the layout it had: the text of every value the
    migration does not change is kept as it is, the keys keep their order and
    the added ones follow them, and the values it changes are written with
    the indentation of the file, escaping the characters which are not ASCII
    when the file does, with its final newline, see `_dumped`. A rewritten
    text which does not read back as the migrated record is refused. A record
    of this version is left as it is, so a migration which runs twice changes
    nothing the second time. Every file is checked before the first one is
    written.

    Args:
        path: a record directory, e.g. `fits/<fit id>/` of a model, the out of
            a fit, or one file.
        count_weighting: the count weighting of settings without one, `smallest`
            (the rule of sbmlsim 0.59 and earlier) by default; a record which
            names another one than a given one is refused.
        repository: the URL of the remote of the repository the fits ran in,
            `https://<host>/<path>` (`sbmlsim.fit.provenance.remote_url`),
            for a provenance which names the directory of the repository
            (`root`); `None` records a repository without a known remote.
        dry_run: write nothing, only report what would change.

    Returns:
        The files which changed and the ones which had the schema already,
        and the profile likelihoods of fits which did not converge.

    Raises:
        FileNotFoundError: if `path` does not exist.
        MigrationError: for a `repository` which is no URL of a remote, for a
            record which cannot be migrated, naming the file and the field,
            or whose rewritten text does not read back as the migrated
            record, naming the file, before anything is written.
    """
    root = Path(path)
    if not root.exists():
        raise FileNotFoundError(f"'{root}' does not exist.")
    weighting = None if count_weighting is None else CountWeightingType(count_weighting)
    if repository is not None and remote_url(repository) != repository:
        raise MigrationError(
            f"The repository {repository!r} is no URL of a remote "
            f"('https://<host>/<path>', see `sbmlsim.fit.provenance.remote_url`)."
        )
    files = [root] if root.is_file() else sorted(root.rglob("*.json"))
    rewritten: list[tuple[Path, str]] = []
    unchanged: list[Path] = []
    not_converged: list[Path] = []
    for file in files:
        text = file.read_text(encoding="utf-8")
        try:
            data = json.loads(text)
        except ValueError as err:
            raise MigrationError(f"'{file}' is no JSON: {err}") from err
        try:
            migrated = _migrated(data, weighting, repository)
        except MigrationError as err:
            raise MigrationError(f"'{file}': {err}") from err
        if migrated is None:
            continue
        if _is_not_converged(migrated):
            not_converged.append(file)
        if _same_json(migrated, data):
            unchanged.append(file)
            continue
        content = _dumped(migrated, text)
        try:
            reads_back = _same_json(json.loads(content), migrated)
        except ValueError:
            reads_back = False
        if not reads_back:
            # a fault of `_dumped`, which must not write a record which
            # differs from the migrated one
            raise MigrationError(
                f"'{file}': the rewritten text does not read back as the migrated "
                f"record, nothing was written."
            )
        rewritten.append((file, content))
    if not dry_run:
        for file, content in rewritten:
            write_text_atomic(file, content)
    return MigrationResult(
        changed=tuple(file for file, _ in rewritten),
        unchanged=tuple(unchanged),
        not_converged=tuple(not_converged),
    )


def _dumped(data: Any, text: str) -> str:
    """Get data as JSON in the layout of the text it was read from.

    The text of every value which the migration did not change is kept as it
    is, e.g. the trajectories of a differential evolution which a record holds
    as compact lines, so a migrated file differs from the file it was read
    from by the fields the migration changed only, and every number keeps its
    text. An object which changed is written again member by member, its keys
    in the order of the text and the added keys after them, and an array which
    changed but not its length element by element; a value of neither kind,
    e.g. an added field, is written by `json.dumps`.

    A value written again keeps the layout of its text: the indentation of
    the file (the one of its second line, none for a file of one line), the
    separators of a value of one line, e.g. a compact array, the escapes of
    the characters which are not ASCII when the file is ASCII only, and the
    final newline of the file.

    Args:
        data: the migrated data.
        text: the text of the file it was read from, which `json.loads` read.

    Returns:
        The text of the migrated file.
    """
    lines = text.strip().splitlines()
    indent = len(lines[1]) - len(lines[1].lstrip(" ")) if len(lines) > 1 else None
    newline = "\n" if text.endswith("\n") else ""
    layout = _Layout(indent=indent, ensure_ascii=text.isascii())
    # the text is valid JSON (`json.loads` read it), so the positions of its
    # values are found without checks of the syntax; an object with a key
    # twice, at any level, is written again as a whole
    start = _skip(text, 0)
    old, end = _DECODER.raw_decode(text, start)
    return _spliced(old, data, text, (start, end), 0, layout) + newline


#: the decoder which finds the end of a value in the text of a record
_DECODER = json.JSONDecoder()

#: the whitespace of JSON
_WHITESPACE = re.compile(r"[ \t\n\r]*")


@dataclass(frozen=True)
class _Layout:
    """The layout in which a value of a migrated file is written, see `_dumped`.

    Attributes:
        indent: the indentation of a level of nesting, `None` for one line.
        ensure_ascii: whether the characters which are not ASCII are escaped.
        item_separator: the separator of the items of a value of one line.
        key_separator: the separator of a key and its value on one line.
    """

    indent: int | None
    ensure_ascii: bool
    item_separator: str = ", "
    key_separator: str = ": "

    def inline(self, item_separator: str, key_separator: str) -> _Layout:
        """Get the layout of a value of one line with the given separators."""
        return _Layout(None, self.ensure_ascii, item_separator, key_separator)

    def dumps(self, value: Any, level: int) -> str:
        """Get a value as JSON at a level of nesting of the file."""
        if self.indent is None:
            return json.dumps(
                value,
                ensure_ascii=self.ensure_ascii,
                separators=(self.item_separator, self.key_separator),
            )
        text = json.dumps(value, indent=self.indent, ensure_ascii=self.ensure_ascii)
        # a string of JSON holds no newline, every newline is one of the layout
        return text.replace("\n", "\n" + " " * (self.indent * level))

    def join(self, items: list[str], brackets: str, level: int) -> str:
        """Get the text of an object or an array of the texts of its items."""
        if self.indent is None:
            return brackets[0] + self.item_separator.join(items) + brackets[1]
        inner = "\n" + " " * (self.indent * (level + 1))
        outer = "\n" + " " * (self.indent * level)
        return brackets[0] + inner + ("," + inner).join(items) + outer + brackets[1]


def _skip(text: str, index: int) -> int:
    """Get the index of the first character after the whitespace at an index."""
    match = _WHITESPACE.match(text, index)
    return match.end() if match else index


@dataclass(frozen=True)
class _Members:
    """The members of an object in the text of a record.

    Attributes:
        spans: the start and end of the text of the value of every key, in the
            order of the text.
        item_separator: the text between the first two members, `None` for an
            object of fewer.
        key_separator: the text between the first key and its value, `None`
            for an empty object.
    """

    spans: dict[str, tuple[int, int]]
    item_separator: str | None
    key_separator: str | None


def _members(text: str, start: int) -> _Members | None:
    """Get the members of an object of the text of a record.

    Args:
        text: the text of a JSON document, which `json.loads` read.
        start: the index of the `{` of the object.

    Returns:
        The members, `None` for an object with a key twice.
    """
    spans: dict[str, tuple[int, int]] = {}
    item_separator: str | None = None
    key_separator: str | None = None
    index = _skip(text, start + 1)
    if text[index] == "}":
        return _Members(spans, None, None)
    while True:
        key, after_key = _DECODER.raw_decode(text, index)
        index = _skip(text, _skip(text, after_key) + 1)  # the `:`
        if key_separator is None:
            key_separator = text[after_key:index]
        _, end = _DECODER.raw_decode(text, index)
        if key in spans:
            return None
        spans[key] = (index, end)
        index = _skip(text, end)
        if text[index] == "}":
            return _Members(spans, item_separator, key_separator)
        index = _skip(text, index + 1)  # the `,`
        if item_separator is None:
            item_separator = text[end:index]


def _elements(text: str, start: int) -> tuple[list[tuple[int, int]], str | None]:
    """Get the elements of an array of the text of a record.

    Args:
        text: the text of a JSON document, which `json.loads` read.
        start: the index of the `[` of the array.

    Returns:
        The start and end of the text of every element, and the text between
        the first two elements, `None` for an array of fewer.
    """
    elements: list[tuple[int, int]] = []
    separator: str | None = None
    index = _skip(text, start + 1)
    if text[index] == "]":
        return elements, None
    while True:
        _, end = _DECODER.raw_decode(text, index)
        elements.append((index, end))
        index = _skip(text, end)
        if text[index] == "]":
            return elements, separator
        index = _skip(text, index + 1)  # the `,`
        if separator is None:
            separator = text[end:index]


def _spliced(
    old: Any,
    new: Any,
    text: str,
    span: tuple[int, int],
    level: int,
    layout: _Layout,
) -> str:
    """Get the text of a migrated value, keeping the text of what did not change.

    Args:
        old: the value as it was read.
        new: the migrated value.
        text: the text the value was read from.
        span: the start and end of the text of the value.
        level: the level of nesting of the value in the file.
        layout: the layout of the file.

    Returns:
        The text of the migrated value at its level of nesting.
    """
    if _same_json(old, new):
        return text[span[0] : span[1]]
    one_line = "\n" not in text[span[0] : span[1]]
    items: list[str]
    if isinstance(old, dict) and isinstance(new, dict) and new:
        members = _members(text, span[0])
        if members is None:
            return layout.dumps(new, level)
        if one_line:
            layout = layout.inline(
                members.item_separator or ", ", members.key_separator or ": "
            )
        # the keys of the text in its order, then the added ones
        keys = [key for key in members.spans if key in new]
        keys += [key for key in new if key not in members.spans]
        separator = layout.key_separator if layout.indent is None else ": "
        items = [
            layout.dumps(key, 0)
            + separator
            + (
                _spliced(
                    old[key], new[key], text, members.spans[key], level + 1, layout
                )
                if key in members.spans
                else layout.dumps(new[key], level + 1)
            )
            for key in keys
        ]
        return layout.join(items, "{}", level)
    if isinstance(old, list) and isinstance(new, list) and len(old) == len(new):
        elements, item_separator = _elements(text, span[0])
        if one_line:
            layout = layout.inline(item_separator or ", ", layout.key_separator)
        items = [
            _spliced(o, n, text, element, level + 1, layout)
            for o, n, element in zip(old, new, elements, strict=True)
        ]
        return layout.join(items, "[]", level)
    if one_line:
        return layout.inline(layout.item_separator, layout.key_separator).dumps(
            new, level
        )
    return layout.dumps(new, level)


def migrate_settings(
    settings: Mapping[str, Any], count_weighting: CountWeightingType | None = None
) -> dict[str, Any]:
    """Get stored settings of a fit in the schema of `FitSettings.to_dict`.

    Args:
        settings: the stored settings.
        count_weighting: the count weighting of settings without one,
            `smallest` without; settings which name another one than a given
            one are refused.

    Returns:
        The settings with every field, in the order `to_dict` writes them.

    Raises:
        MigrationError: for settings which lack a setting the readers of
            sbmlsim 0.61 required or read in two ways, or name another count
            weighting than the given one.
    """
    missing = [name for name in _SETTINGS_REQUIRED if name not in settings]
    if missing:
        raise MigrationError(
            f"the settings of the fit lack {missing}, which cannot be inferred."
        )
    stored = settings.get("count_weighting")
    if (
        stored is not None
        and count_weighting is not None
        and CountWeightingType(stored) is not count_weighting
    ):
        raise MigrationError(
            f"the settings name the count weighting '{stored}', not "
            f"'{count_weighting.value}'."
        )
    values: dict[str, Any] = {
        **_SETTING_DEFAULTS,
        **{k: v for k, v in settings.items() if k not in _REMOVED_SETTINGS},
    }
    if stored is None:
        values["count_weighting"] = (
            count_weighting or CountWeightingType.SMALLEST
        ).value
    values["absolute_tolerance"] = _tolerance(values["absolute_tolerance"])
    extra = sorted(set(values) - set(SETTING_NAMES))
    if extra:
        raise MigrationError(f"the settings of the fit have unknown fields {extra}.")
    return {name: values[name] for name in SETTING_NAMES}


def _tolerance(value: Any) -> dict[str, Any]:
    """Get an absolute tolerance of stored settings as `AbsoluteTolerance.to_dict`."""
    if isinstance(value, Mapping):
        return {
            "amount": value["amount"],
            "concentration": value["concentration"],
            "other": value["other"],
            "ids": dict(value.get("ids", {})),
            "relative": value.get("relative"),
            "scales": dict(value.get("scales", {})),
        }
    return AbsoluteTolerance.of(float(value)).to_dict()


def _migrated(
    data: Any, weighting: CountWeightingType | None, repository: str | None = None
) -> Any:
    """Get a record of a fit in the schema of this version, `None` for no record.

    Raises:
        MigrationError: for a record which cannot be migrated.
    """
    if not isinstance(data, dict):
        return None
    if {"fits", "parameters", "trajectories"} <= set(data):
        return _result(data, weighting, repository)
    if {"profiles", "fit_settings", "parameter_set"} <= set(data):
        return _identifiability(data, weighting)
    if {"matrix", "pids", "scale", "cost"} <= set(data):
        return _fisher(data)
    if {"covariance", "pids", "lower_bounds", "upper_bounds"} <= set(data):
        return _with_defaults(data, _POSTERIOR_DEFAULTS)
    if set(data) == {"sets"} and isinstance(data["sets"], list):
        return {"sets": [_parameter_set(s) for s in data["sets"]]}
    return None


def _parameter_set(data: Any) -> dict[str, Any]:
    """Get a parameter set, `ParameterSet.to_dict`, in the current schema."""
    if not isinstance(data, Mapping) or not {"sid", "values"} <= set(data):
        raise MigrationError("a parameter set lacks its 'sid' or its 'values'.")
    return _with_defaults(data, _PARAMETER_SET_DEFAULTS)


def _result(
    data: dict[str, Any],
    weighting: CountWeightingType | None,
    repository: str | None = None,
) -> dict:
    """Get the result of a fit, or of one of its runs, in the current schema."""
    out = dict(data)
    if out.get("settings") is not None:
        out["settings"] = migrate_settings(out["settings"], weighting)
    if "units" not in out:
        out["units"] = {p["pid"]: p.get("unit") for p in out["parameters"]}
    if "settings" not in out:
        out["settings"] = None
    out["fits"] = [_run(fit) for fit in out["fits"]]
    if out.get("provenance") is not None:
        provenance = _with_defaults(out["provenance"], _PROVENANCE_DEFAULTS)
        provenance["arguments"] = _arguments(provenance["arguments"])
        if isinstance(start := provenance["arguments"].get("start"), str):
            # a path of the machine of the fit, sbmlsim 0.79 and earlier
            provenance["arguments"]["start"] = start_name(start)
        provenance["git"] = _git(provenance["git"], repository)
        out["provenance"] = provenance
    else:
        out["provenance"] = None
    if "optimizer_of" not in out:
        # the fits which did not record where their optimizer ran, of sbmlsim
        # 0.27 or earlier, ran the optimizer of SciPy in python
        out["optimizer_of"] = RUN_IN_PYTHON
    if "error_groups" not in out:
        noise = [p["pid"] for p in out["parameters"] if "role" in p]
        if noise:
            # the observables of the error groups are no part of the result
            # of sbmlsim 0.74 and earlier, they cannot be inferred
            raise MigrationError(
                f"the result of a fit estimated the noise parameters {noise} "
                f"and does not record the observables of their error groups "
                f"('error_groups'): fit it again."
            )
        out["error_groups"] = []
    # the order `OptimizationResult.to_dict` writes, the derived failed runs last
    order = ["sid", "opid", "parameters", "fits", "trajectories", "units"]
    order += ["settings", "provenance", "prior_correlation", "optimizer_of"]
    order += ["error_groups"]
    return _ordered(out, order)


def _run(fit: Any) -> Any:
    """Get a run of a fit without the engine of its optimizer arguments.

    Raises:
        MigrationError: for a run of another engine than the engine core.
    """
    if not isinstance(fit, dict):
        return fit
    kwargs = fit.get("optimizer_kwargs")
    if not isinstance(kwargs, dict) or "engine" not in kwargs:
        return fit
    engine = kwargs["engine"]
    if engine not in _CORE_NAMES:
        raise MigrationError(
            f"a run of the fit ran on the engine '{engine}', not on the engine core."
        )
    return {
        **fit,
        "optimizer_kwargs": {k: v for k, v in kwargs.items() if k != "engine"},
    }


def _git(git: Any, repository: str | None) -> Any:
    """Get the git revision of a provenance with the remote of its repository.

    sbmlsim 0.78 and earlier recorded the directory of the repository
    (`root`), a path of the machine of the fit; it is replaced by the URL of
    the remote the caller gives, `None` without, in the order of `GitInfo`.
    """
    if not isinstance(git, Mapping) or "root" not in git:
        return git
    rest = {k: v for k, v in git.items() if k != "root"}
    return {"repository": repository, **rest}


def _arguments(arguments: Mapping[str, Any]) -> dict[str, Any]:
    """Get the arguments of a provenance without the switches of removed engines.

    Raises:
        MigrationError: for an argument which names another engine or the
            optimizer of python.
    """
    out = dict(arguments)
    for name, dropped in _REMOVED_ARGUMENTS.items():
        if name not in out:
            continue
        value = out.pop(name)
        if dropped is not None and value not in dropped:
            raise MigrationError(
                f"the provenance names the argument {name}={value!r}, which no fit "
                f"of the engine core ran with."
            )
    return out


def _identifiability(
    data: dict[str, Any], weighting: CountWeightingType | None
) -> dict[str, Any]:
    """Get a profile likelihood in the current schema."""
    out = dict(data)
    out["fit_settings"] = migrate_settings(out["fit_settings"], weighting)
    out["parameter_set"] = _parameter_set(out["parameter_set"])
    settings = dict(out["settings"])
    scan_timeout = settings.pop("scan_timeout", None)
    if scan_timeout is not None:
        raise MigrationError(
            f"the profile settings have the scan_timeout {scan_timeout} s of the "
            f"python of sbmlsim 0.57, which no setting of this version expresses."
        )
    settings.setdefault("timeout", None)
    out["settings"] = settings
    out.setdefault("duration", 0.0)
    out.setdefault("incomplete", {})
    if "profiles_of" not in out:
        # the profiles of sbmlsim 0.27 and earlier were walked in python
        out["profiles_of"] = RUN_IN_PYTHON
    return _classified(out)


def _classified(data: dict[str, Any]) -> dict[str, Any]:
    """Get a profile likelihood of the current schema classified as this version does.

    A fit whose profiles found a better optimum beyond the threshold did not
    converge: its profiles get the classification `not_converged` and no
    confidence intervals, which sbmlsim 0.74 and earlier wrote as intervals
    collapsed onto the fitted values, classified `identifiable` (#946). The
    profiles of a fit which converged are kept as they are.

    Raises:
        MigrationError: for a profile likelihood which is not read.
    """
    from sbmlsim.fit.identifiability import Identifiability, IdentifiabilityResult

    try:
        result = IdentifiabilityResult.from_dict(data)
    except (KeyError, TypeError, ValueError) as err:
        raise MigrationError(f"the profile likelihood is not read: {err}") from err
    if not result.not_converged:
        return data
    profiles = {}
    for pid, profile in data["profiles"].items():
        profiles[pid] = {
            **profile,
            "ci_lower": None,
            "ci_upper": None,
            "identifiability": Identifiability.NOT_CONVERGED.value,
        }
    return {**data, "profiles": profiles}


def _is_not_converged(data: Any) -> bool:
    """Check whether a migrated record is the profile likelihood of a fit which did not converge."""
    from sbmlsim.fit.identifiability import Identifiability

    return (
        isinstance(data, dict)
        and {"profiles", "fit_settings", "parameter_set"} <= set(data)
        and isinstance(data["profiles"], dict)
        and any(
            isinstance(p, dict)
            and p.get("identifiability") == Identifiability.NOT_CONVERGED
            for p in data["profiles"].values()
        )
    )


def _fisher(data: dict[str, Any]) -> dict[str, Any]:
    """Get a Fisher information in the current schema, with its decomposition."""
    out = _with_defaults(data, _FISHER_DEFAULTS)
    if out.get("inverse") is None or out.get("spectrum") is None:
        import numpy as np

        spectrum, inverse = decomposition(np.asarray(out["matrix"], dtype=float))
        out["inverse"] = [[float(v) for v in row] for row in inverse]
        out["spectrum"] = [float(v) for v in spectrum]
    return out


def _with_defaults(data: Mapping[str, Any], defaults: Mapping[str, Any]) -> dict:
    """Get a dictionary with the missing fields of the defaults appended."""
    out = dict(data)
    for key, value in defaults.items():
        if key not in out:
            out[key] = json.loads(json.dumps(value))
    return out


def _ordered(data: Mapping[str, Any], order: Iterable[str]) -> dict[str, Any]:
    """Get a dictionary with the keys of the order first, in that order."""
    keys = [key for key in order if key in data]
    keys += [key for key in data if key not in keys]
    return {key: data[key] for key in keys}


def _same_json(a: Any, b: Any) -> bool:
    """Compare two JSON values, a `NaN` with itself and not the order of keys.

    The order of the keys of an object means nothing to a reader of a record,
    and the migration keeps the order of the file it reads, see `_dumped`.
    """
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(
            _same_json(x, y) for x, y in zip(a, b, strict=True)
        )
    if isinstance(a, float) and isinstance(b, float):
        return a == b or (math.isnan(a) and math.isnan(b))
    return type(a) is type(b) and a == b
