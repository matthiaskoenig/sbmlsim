"""Manage units and units conversions.

Used for model and data unit conversions.
"""

from __future__ import annotations

import hashlib
import html
import json
import logging
import math
import os
import re
import shutil
import sys
import tempfile
import threading
import warnings
from collections.abc import Iterator, Mapping, MutableMapping
from pathlib import Path
from tokenize import TokenError
from typing import Any, ClassVar, Final

import libsbml

# Disable Pint's old fallback behavior (must come before importing Pint)
os.environ["PINT_ARRAY_PROTOCOL_FALLBACK"] = "0"

import pint
from pint import UnitRegistry
from pint.errors import DimensionalityError, PintError, UndefinedUnitError
from pint.facets.plain import PlainQuantity, PlainUnit

from sbmlsim.engine import core_module

#: type of the quantities of a unit registry; `pint.Quantity` is a subclass, the
#: registry itself creates `PlainQuantity` instances
Quantity = PlainQuantity

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    Quantity([])

logger = logging.getLogger(__name__)

UdictType = dict[str, str]


#: the environment variable which gives the directory of the cache of the parsed
#: definitions of pint, `""` turns the cache off
CACHE_ENV = "SBMLSIM_UNITS_CACHE"

#: the format of the cache, raised when `_pint_registry` changes what it stores
CACHE_FORMAT = 1


def cache_folder() -> Path | None:
    """Get the directory of the cache of the parsed definitions of pint.

    Returns:
        `SBMLSIM_UNITS_CACHE` if it is set (`None` for an empty value), else
        `sbmlsim/units` in the user cache, i.e. in `XDG_CACHE_HOME` or `~/.cache`.
        The directory below it is named by the version of pint and of python and
        `CACHE_FORMAT`; pint keys every entry by the content of the file it parsed.
    """
    root = os.environ.get(CACHE_ENV)
    if root is None:
        base = os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
        root = str(Path(base) / "sbmlsim" / "units")
    if not root:
        return None
    version = f"pint-{pint.__version__}-py{sys.version_info.major}.{sys.version_info.minor}-{CACHE_FORMAT}"
    return Path(root) / version


def _pint_registry() -> UnitRegistry:
    """Create the registry of pint, with the parsed definitions from the disk cache.

    Parsing the definitions of pint takes more than half of the time to create
    the registry. They are kept in a directory which is complete when it is
    published: the first process builds it in a private directory of the same
    parent and renames it (atomic, so processes which build at once and a
    reader never see a partial file, and the loser of the rename discards its
    copy). A directory which cannot be created, read or written, or is
    corrupt, gives the registry without a cache.
    """
    try:
        folder = cache_folder()
        if folder is not None:
            if not folder.is_dir():
                folder.parent.mkdir(parents=True, exist_ok=True)
                building = Path(
                    tempfile.mkdtemp(prefix=f".{folder.name}.", dir=folder.parent)
                )
                try:
                    pint.UnitRegistry(on_redefinition="ignore", cache_folder=building)
                    building.rename(folder)
                except OSError:
                    shutil.rmtree(building, ignore_errors=True)
            return pint.UnitRegistry(on_redefinition="ignore", cache_folder=folder)
    except Exception as err:
        logger.debug("The cache of the units is not used: %s", err)
    return pint.UnitRegistry(on_redefinition="ignore")


def _create_registry() -> UnitRegistry:
    """Create the unit registry of the package with the units sbmlsim defines.

    The units of a model are not defined in it: a model stores the expression
    of every unit definition (`Units.udef_to_str`), so two models which use
    one id for different units never share a definition. The exception is a
    unit definition with a factor which is no prefix, see
    `UnitsInformation.model_uid_dict`.

    The registry defines no international unit (`IU`): it is specific to a
    substance, so a model or a user defines the one they need under a name of
    the substance, e.g. `define_unit("IU_insulin = 0.0347 * mg")`, or as a
    count.
    """
    registry = _pint_registry()
    # pint defines `percent` as dimensionless; a registry without the cache has
    # resolved its root unit (`dimensionless`) while it was built and keeps it
    # when `percent` is defined again below, so a registry from the cache
    # resolves it now, to be the same registry
    registry.get_root_units("percent")
    registry.define("none = count")
    registry.define("item = count")
    registry.define("percent = 0.01*count")
    return registry


#: the unit registry of the package, every model, experiment and fit uses it
ureg: UnitRegistry = _create_registry()

#: the note of an error of `Q` for a unit pint does not define
_Q_NOTE = (
    "`sbmlsim.Q` takes the units of pint. A unit id of an SBML model, e.g. "
    "`mg_per_min`, is resolved by `model.Q(value, unit)` of the "
    "`SBMLModel` or by `experiment.Q(value, unit)` of the "
    "`SimulationExperiment`, whose models the runner loads before `initialize`."
)

#: the note of an error for an international unit which nothing defines
_INTERNATIONAL_UNIT_NOTE = (
    "The unit registry of sbmlsim defines no international unit (`IU`) since "
    "#263: an international unit is specific to a substance. Define the one the "
    "code or the data needs before it is used, under a name of the substance, "
    'e.g. `sbmlsim.units.define_unit("IU_insulin = 0.0347 * mg")`, or as a '
    'count, `sbmlsim.units.define_unit("IU = count")`.'
)


def international_unit_note(err: Exception) -> str | None:
    """Get the note how to define an international unit for an error of one.

    Args:
        err: the error of reading a unit.

    Returns:
        The note for an `UndefinedUnitError` of a name which is `IU`, ends in
        `IU` (`µIU`, `mIU`) or starts with `IU_` (`IU_per_ml`), else `None`.
    """
    if not isinstance(err, UndefinedUnitError):
        return None
    names = err.unit_names
    for name in (names,) if isinstance(names, str) else names:
        if name.endswith("IU") or name.startswith("IU_"):
            return _INTERNATIONAL_UNIT_NOTE
    return None


class _Quantities:
    """The quantities of the registry of the package, `Q(10, "mg")`.

    `Q` takes the units of pint and the ones the registry adds, not the unit
    ids of a model: `SBMLModel.Q` and `SimulationExperiment.Q`
    resolve those, see `UnitsInformation.quantity`. The class methods of the
    quantities of the registry are the ones of `Q`, e.g. `Q.from_list`, and
    `isinstance(x, Q)` checks for a quantity of the registry.
    """

    def __call__(self, value: Any, units: str | PlainUnit | None = None) -> Quantity:
        """Create a quantity of the registry of the package.

        Args:
            value: the magnitude, a number or an array.
            units: the unit, dimensionless without one.

        Returns:
            The quantity.

        Raises:
            UndefinedUnitError: for a unit pint does not define, with a note
                which names the quantities of a model and of an experiment,
                and for an international unit how to define one.
        """
        try:
            return ureg.Quantity(value, units)
        except UndefinedUnitError as err:
            if note := international_unit_note(err):
                err.add_note(note)
            err.add_note(_Q_NOTE)
            raise

    def __getattr__(self, name: str) -> Any:
        """Get an attribute of the quantities of the registry, e.g. `from_list`."""
        if name.startswith("__"):
            raise AttributeError(name)
        return getattr(ureg.Quantity, name)

    def __instancecheck__(self, instance: Any) -> bool:
        """Check whether an object is a quantity of the registry, `isinstance(x, Q)`."""
        return isinstance(instance, ureg.Quantity)

    def __repr__(self) -> str:
        """Get the name of the quantities."""
        return "sbmlsim.units.Q"


#: the quantities of the registry of the package, `Q(10, "mg")`, see
#: `_Quantities`
Q = _Quantities()


#: a token of a unit string: a number, whose exponent is part of it, or a word
_UNIT_TOKEN = re.compile(r"(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?|\w+")

#: an identifier, the form of a unit id of SBML
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


#: the name of the unit kind celsius of SBML Level 2 Version 1 in libsbml
#: (`libsbml.UnitKind_toString`), which is no unit of pint, see `Units._is_celsius`
CELSIUS = "Celsius"

#: the attribute of a unit of the kind celsius as libsbml writes it, also into a
#: document it converted to level 3, whose units keep the kind
_LIBSBML_CELSIUS = re.compile(r'(<unit\b[^>]*\bkind=")Celsius(")')


def sbml_unit_kinds(sbml: str) -> str:
    """Get an SBML with the unit kind celsius spelled as the specification spells it.

    libsbml writes the kind of a unit of SBML Level 2 Version 1 in degrees
    Celsius as `Celsius`, also when it writes a model it read or converted to
    level 3, while SBML names it `celsius`, which the compiler of sbmlsim-core
    reads as the temperature on the Celsius scale (`degC`), as sbmlsim does
    (`Units._is_celsius`). Every other text is unchanged.

    Args:
        sbml: the SBML, e.g. of a model as its engine loads it.

    Returns:
        The SBML with `kind="celsius"` for every unit of that kind.
    """
    if "Celsius" not in sbml:
        return sbml
    return _LIBSBML_CELSIUS.sub(r"\1celsius\2", sbml)


#: the units `define_unit` and the unit definitions of the models
#: (`UnitsInformation._define`) defined in the registry of the package, the name
#: and its expression in the order of their definitions, which the requests of
#: sbmlsim-core carry (`host_units`); a name which the registry had already as
#: the same unit, e.g. the `mmHg` of pint which a model defines as `133.32239 N/m^2`,
#: is none of them: the registry keeps its own definition, which sbmlsim-core has
#: as well, and the expression of the model is not what the host converts with
_HOST_UNITS: dict[str, str] = {}


def host_units(text: str | Mapping[str, Any]) -> dict[str, str]:
    """Get the units of `define_unit` and of the models which a request of sbmlsim-core needs.

    The registry of sbmlsim-core has the builtin units of pint which sbmlsim
    uses, not the units a model or a study defines in the registry of the
    package, so a request carries the ones it uses (`units` of `scan/1`): a
    definition whose name an identifier of a unit of the request is, with or
    without a prefix of pint (`milliIU_insulin`), and the definitions those
    name, in the order of their definitions; a shorter name inside a longer
    one (`IU` in `IU_insulin`) is not named. The units of a request are its
    texts under a key of units (`_unit_texts`: `unit`, `units` and a key
    ending in `_unit` or `_units`, e.g. `time_unit`), so an id, a selection, a
    formula or a description which is the name of a unit is none of them and
    the request does not depend on the units the process defined before; a
    text which is no JSON, or the text of a JSON string, is a unit itself. A
    unit no request uses is left out, so a definition which the registry of
    sbmlsim-core does not read fails only the requests which use it.

    A unit of pint which the registry of sbmlsim-core does not have, e.g.
    `psi`, is carried as well, with the factor and the root units pint gives
    it (`_definition_for_core`), so the two tables need not agree and a
    request carries every unit it uses (sbmlsim #753). Such a definition comes
    before the ones of the host, which may name it.

    Args:
        text: a request mapping, a request as JSON text, or the text of a unit.

    Returns:
        The name and the expression of every unit it needs.
    """
    prefixes = _package_registry()._prefixes
    units = _unit_texts_of(text) if isinstance(text, str) else _unit_texts(text, False)
    text_of_units = " ".join(units)
    named = _named_units(text_of_units, prefixes)
    needed: set[str] = set()
    # the later definitions may name the earlier ones, never the other way
    for name in reversed(_HOST_UNITS):
        if name in named:
            needed.add(name)
            named |= _named_units(_HOST_UNITS[name], prefixes)
    host = {n: e for n, e in _HOST_UNITS.items() if n in needed}
    return {**_units_of_pint(text_of_units, host, prefixes), **host}


#: the definition a request carries for a unit of pint, by its name: the
#: expression of `_definition_for_core` for a unit the registry of sbmlsim-core
#: lacks and `None` for one it has, which it converts with its own definition
_CORE_UNITS: dict[str, str | None] = {}

#: the lock of `_CORE_UNITS`, which the threads of a scan fill together
_CORE_UNITS_LOCK = threading.Lock()


def _units_of_pint(
    text: str, host: Mapping[str, str], prefixes: Mapping[str, object]
) -> dict[str, str]:
    """Get the definitions of the units of a request which sbmlsim-core lacks.

    A unit of the host with a prefix of pint (`milliIU_insulin`) is left out:
    the request carries the unit it names and the engine applies the prefix,
    as it does for a unit of pint.

    Args:
        text: the unit texts of the request.
        host: the units of the host the request carries, whose expressions may
            name a unit of pint as well.
        prefixes: the prefixes of pint.

    Returns:
        The name and the definition of every unit of pint the engine does not
        have, in the order they are named.
    """
    identifiers = _IDENTIFIER.findall(text)
    identifiers += [i for e in host.values() for i in _IDENTIFIER.findall(e)]
    definitions: dict[str, str] = {}
    for identifier in dict.fromkeys(identifiers):
        if identifier in definitions or _names_a_host_unit(identifier, host, prefixes):
            continue
        definition = _core_definition(identifier)
        if definition is not None:
            definitions[identifier] = definition
    return definitions


def _names_a_host_unit(
    identifier: str, host: Mapping[str, str], prefixes: Mapping[str, object]
) -> bool:
    """Check whether an identifier is a unit of the host, with or without a prefix."""
    return any(
        identifier == name
        or (identifier.endswith(name) and identifier[: -len(name)] in prefixes)
        for name in host
    )


def _core_definition(name: str) -> str | None:
    """Get the definition of a unit which a request carries for sbmlsim-core.

    The answer is kept per name (`_CORE_UNITS`), so the registry of the engine
    is asked once per unit and process.

    Args:
        name: the identifier of a unit text of a request.

    Returns:
        Its definition, `None` for a unit the engine has, for an identifier
        which is no unit of the host and where the bindings are missing.
    """
    with _CORE_UNITS_LOCK:
        if name in _CORE_UNITS:
            return _CORE_UNITS[name]
    definition = _definition_for_core(name)
    with _CORE_UNITS_LOCK:
        _CORE_UNITS[name] = definition
    return definition


def _definition_for_core(name: str) -> str | None:
    """Get the definition of a unit of pint which sbmlsim-core does not have.

    The engine is asked whether it reads the name (`Registry.parse` of its
    units, which raises for a name it does not have), and the host writes the
    unit it knows as the factor and the root units of pint, e.g.
    `pound_force_per_square_inch` as `6894.757293168363 kilogram / meter /
    second ** 2`. A unit with an offset (`degC`) is no factor of its root
    units and is left to the engine, which refuses it with its own message.

    Args:
        name: the identifier of a unit text of a request.

    Returns:
        Its definition, `None` for a unit the engine has or the host cannot
        write as a factor of root units.
    """
    try:
        registry = core_units_registry()
    except ImportError:  # no bindings: the request is not sent either
        return None
    try:
        registry.parse(name)
    except Exception:  # the engine does not have it, the host may
        pass
    else:
        return None
    try:
        unit = _package_registry().Unit(name)
        one = (1.0 * unit).to_base_units()
        two = (2.0 * unit).to_base_units()
    except Exception:  # no unit of the host either
        return None
    if two.magnitude != 2.0 * one.magnitude:
        logger.debug("The unit '%s' has an offset and is left to the engine.", name)
        return None
    return f"{one.magnitude!r} {one.units}"


def core_units_registry() -> Any:
    """Get the unit registry of sbmlsim-core, created once per process.

    Returns:
        `sbmlsim_core.units.Registry`, with the units of pint the engine has.

    Raises:
        ImportError: when the bindings are not installed.
    """
    global _CORE_REGISTRY
    if _CORE_REGISTRY is None:
        _CORE_REGISTRY = core_module("units").Registry()
    return _CORE_REGISTRY


#: the registry of sbmlsim-core, `core_units_registry`
_CORE_REGISTRY: Any = None


def _is_unit_key(key: object) -> bool:
    """Check whether a key of a request holds units: `unit`, `units`, `*_unit(s)`."""
    return isinstance(key, str) and (
        key in ("unit", "units") or key.endswith(("_unit", "_units"))
    )


def _unit_texts_of(text: str) -> list[str]:
    """Get the units of a request as JSON text, or of the text of a unit.

    A text which is no JSON is a unit (`"mIU_insulin/min"`); of a JSON value,
    a string at the top or in a list at the top is a unit (the arguments of a
    call, `units_of_host(d, unit)`), and so is every string under a key of
    units, see `_unit_texts`.
    """
    try:
        value = json.loads(text)
    except ValueError:
        return [text]
    items = value if isinstance(value, list) else [value]
    return [
        unit
        for item in items
        for unit in ([item] if isinstance(item, str) else _unit_texts(item, False))
    ]


def _unit_texts(value: Any, under: bool) -> Iterator[str]:
    """Get the strings of a JSON value which are units.

    A string is a unit when it is under a key of units (`_is_unit_key`), at
    any depth below it; a key itself is none (the outputs of a map of units
    by output).

    Args:
        value: the value, JSON types.
        under: whether the value is under a key of units.

    Yields:
        The units of the value.
    """
    if isinstance(value, str):
        if under:
            yield value
    elif isinstance(value, Mapping):
        for key, item in value.items():
            yield from _unit_texts(item, under or _is_unit_key(key))
    elif isinstance(value, (list, tuple)):
        for item in value:
            # Numeric output times and scan values cannot name units.
            if type(item) is not float and type(item) is not int:
                yield from _unit_texts(item, under)


def _named_units(text: str, prefixes: Mapping[str, object]) -> set[str]:
    """Get the units of `define_unit` an identifier of a text names.

    An identifier names a unit if it is the name of the unit or the name with
    a prefix of pint (`milliIU_insulin`, `mIU_insulin`); a longer name which
    only contains a shorter one (`IU_insulin` and `IU`) names the longer one
    only.
    """
    named: set[str] = set()
    for identifier in _IDENTIFIER.findall(text):
        for name in _HOST_UNITS:
            if identifier == name or (
                identifier.endswith(name) and identifier[: -len(name)] in prefixes
            ):
                named.add(name)
    return named


#: the relative tolerance of the factors of a unit defined again and of the unit of
#: its name in the registry which counts them as the same unit (`_same_unit`), the
#: relative tolerance of `numpy.isclose` sbmlsim 0.58 named the units of a model
#: with: the `mmHg` of the models of pkdb_models, `133.32239 N/m^2`, is 1.9e-8 off
#: the one of pint and the `133.322 N/m^2` of `tests/data/units/units_rules.xml`
#: 2.9e-6, which the frozen model units of the scan fixtures name `mmHg`
SAME_UNIT_RTOL = 1e-5


def _same_unit(defined: Quantity, value: Quantity) -> bool:
    """Check whether two quantities are the same unit: the same dimensions and factor.

    The factors to the base units are compared relatively, within
    `SAME_UNIT_RTOL` and without an absolute tolerance, so two units of a small
    factor, e.g. `2.5e-12 g/ml` and `7.1e-12 g/ml`, are different units, which an
    absolute tolerance of the size of their factors counted as one.

    Args:
        defined: a quantity of one of the unit, e.g. of the name in the registry.
        value: a quantity of one of the other unit, e.g. of the expression of a
            definition.

    Returns:
        Whether they are the same unit.
    """
    defined = defined.to_base_units()
    value = value.to_base_units()
    return defined.dimensionality == value.dimensionality and math.isclose(
        defined.magnitude, value.magnitude, rel_tol=SAME_UNIT_RTOL, abs_tol=0.0
    )


def define_unit(definition: str, ureg: UnitRegistry | None = None) -> str:
    """Define a unit in a registry once, e.g. the international unit of a substance.

    The registry of the package ignores a redefinition, so a second model which
    defined a name with another value would silently get the first one. A name
    which is defined already must therefore have the same value (in base units,
    `_same_unit`) and keeps its definition, so a unit of pint defined again is
    no unit of the host (`host_units`); a name of the model and the substance,
    e.g. `IU_ramipril_renin`, keeps the models apart.

    Args:
        definition: `"<name> = <expression>"` in the syntax of pint, e.g.
            `"IU_ramipril_renin = 0.6 * microgram"` or
            `"IU_apixaban_antixa = count"`.
        ureg: the unit registry, the one of the package by default,
            `sbmlsim.units.ureg`; only a registry of your own is passed.

    Returns:
        The name of the unit.

    Raises:
        ValueError: if the definition is not `<name> = <expression>` with an
            identifier as the name, pint cannot evaluate the expression (e.g. an
            unknown unit in it, pint's `UndefinedUnitError`) or the name is
            defined with another value.
    """
    package = ureg is None or ureg is _package_registry()
    if ureg is None:
        ureg = _package_registry()
    name, separator, expression = (part.strip() for part in definition.partition("="))
    if not separator or not name.isidentifier() or not expression:
        raise ValueError(
            f"A unit is defined as '<name> = <expression>', not '{definition}'."
        )
    try:
        value = ureg.Quantity(expression).to_base_units()
    # the errors of pint derive from these (`UndefinedUnitError` from
    # `AttributeError`), the others come from its parser
    except (ArithmeticError, AttributeError, TokenError, TypeError, ValueError) as err:
        raise ValueError(
            f"The unit '{name}' cannot be defined as '{expression}': "
            f"{type(err).__name__}: {err}"
        ) from err
    if name in ureg:
        defined = ureg.Quantity(1, name).to_base_units()
        if not _same_unit(defined, value):
            raise ValueError(
                f"The unit '{name}' is defined as {defined} already, not as "
                f"{value} ({expression}); give the unit of another substance or "
                "model another name."
            )
        # the registry keeps the unit it has, which is the one the host converts
        # with: the unit of pint or of an earlier definition, which is recorded
        # already, so the expression is no unit of the host
        return name
    ureg.define(f"{name} = {expression}")
    if package:
        _HOST_UNITS[name] = expression
    return name


def _record_host_unit(name: str, expression: str, ureg: UnitRegistry) -> None:
    """Record a unit the package defines for the requests of sbmlsim-core.

    Only a unit defined in the registry of the package is recorded: the
    requests convert their quantities with that registry (`host_units`), so a
    unit defined in another registry is no unit of them.

    Args:
        name: the name of the unit.
        expression: its definition, an expression of units.
        ureg: the registry it was defined in.
    """
    if ureg is _package_registry():
        _HOST_UNITS[name] = expression


def unit_identifiers(unit: str) -> list[str]:
    """Get the identifiers of a unit string in their order.

    An identifier is a whole word of the string: `mg` is no identifier of
    `mg_per_min/kg`, and the `e` of the number `1e-3` none of `1e-3*mg`.

    Args:
        unit: the unit string.

    Returns:
        The identifiers, e.g. `["mg_per_min", "kg"]` of `mg_per_min/kg`.
    """
    return [t for t in _UNIT_TOKEN.findall(unit) if _IDENTIFIER.fullmatch(t)]


def replace_unit_ids(unit: str, unit_ids: Mapping[str, str]) -> str:
    """Replace every identifier of a unit string which is a unit id by its expression.

    The expression is put in brackets, so a power or a quotient applies to all
    of it: `mg_per_min^2/kg` with `mg_per_min = mg/min` is
    `(mg/min)^2/kg`; an expression which is a single name and a unit which is
    one unit id are not put in brackets, `mg_per_min` is `mg/min`,
    `mg_per_min` is `mg/min`. Only whole identifiers are replaced, see
    `unit_identifiers`, and only once: the expression of a unit id is a unit of
    pint, whose names are not replaced again. A unit id wins over a unit of
    pint of the same name.

    Args:
        unit: the unit string.
        unit_ids: unit id -> expression of pint.

    Returns:
        The unit string with the expressions of its unit ids.
    """
    if not unit_ids:
        return unit
    if unit.strip() in unit_ids:
        # the expression of a dimensionless unit definition is empty
        return unit_ids[unit.strip()] or "dimensionless"

    def replace(match: re.Match[str]) -> str:
        token = match.group()
        if token not in unit_ids:
            return token
        expression = unit_ids[token] or "dimensionless"
        if _IDENTIFIER.fullmatch(expression):
            # a single name needs no brackets, `1/hr` stays `1/hr`
            return expression
        return f"({expression})"

    return _UNIT_TOKEN.sub(replace, unit)


def _package_registry() -> UnitRegistry:
    """Get the unit registry of the package, for a function with a `ureg` argument."""
    return ureg


#: the predefined unit of a compartment of SBML Level 1 and 2 without units,
#: by its spatial dimensions
#: the unit ids of `_static_unit_ids` by the registry
_STATIC_UNIT_IDS: dict[int, tuple[UnitRegistry, dict[str, str]]] = {}


def _static_unit_ids(ureg: UnitRegistry) -> dict[str, str]:
    """Get the unit ids every model can use, see `UnitsInformation.model_uid_dict`.

    The unit kinds of SBML which pint knows by themselves, no units as
    `dimensionless` and the predefined units of SBML Level 2, computed once
    per registry.
    """
    kept = _STATIC_UNIT_IDS.get(id(ureg))
    if kept is not None and kept[0] is ureg:
        return kept[1]
    uid_dict: dict[str, str] = {}
    # the unit kinds of SBML
    for key in UnitsInformation.sbml_uids:
        try:
            _ = ureg(key)
            uid_dict[key] = key
        except UndefinedUnitError:
            logger.debug("SBML unit kind can not be used in pint: '%s'", key)
    # map no units on dimensionless
    uid_dict[""] = "dimensionless"
    # the predefined units of SBML Level 2
    uid_dict.update(
        {
            "substance": "mole",
            "volume": "litre",
            "area": "meter^2",
            "length": "meter",
            "time": "second",
        }
    )
    _STATIC_UNIT_IDS[id(ureg)] = (ureg, uid_dict)
    return uid_dict


class UnitsInformation(MutableMapping):
    """Storage of units information.

    Used for models or datasets. The units information of a model also has
    the unit ids of the model, which `quantity` resolves.
    """

    def __init__(
        self,
        udict: UdictType,
        ureg: UnitRegistry | None = None,
        *args: Any,
        unit_ids: Mapping[str, str] | None = None,
        declared: Mapping[str, str] | None = None,
        derived: frozenset[str] = frozenset(),
        **kwargs: str,
    ) -> None:
        """Initialize UnitsInformation.

        Behaves like a dict which allows to lookup units by id.

        Args:
            udict: the unit of every identifier, an expression of pint.
            ureg: the unit registry of the expressions, the one of the
                package by default.
            *args: further units, as the arguments of a dict.
            unit_ids: the unit ids of the model and their expressions of pint,
                see `model_uid_dict`; none for the units of a dataset.
            declared: the unit id a parameter or a compartment of the model
                declares by its id, see `declared`; none for a dataset.
            derived: the ids whose unit is derived from math, see `derived`;
                none for a dataset.
            **kwargs: further units, as the arguments of a dict.
        """
        self.udict: UdictType = udict
        #: the ids whose unit is derived from math (a reaction or a kinetic law
        #: by its kinetic law), which the contract of the units of a plan
        #: leaves out, see `entity_items`
        self.derived: frozenset[str] = derived
        self.ureg: UnitRegistry = ureg if ureg is not None else _package_registry()
        #: unit id of the model -> expression of pint, see `quantity`
        self.unit_ids: dict[str, str] = dict(unit_ids) if unit_ids else {}
        #: parameter or compartment id -> the unit id it declares (its attribute
        #: `units`), which its expression of `udict` resolves; the expression
        #: is the unit, the id may say more, e.g. that a temperature whose
        #: expression is `kelvin` is declared `delta_degC`, a reading on the
        #: Celsius scale in a step of a kelvin (`sbmlsim.serve.runner`)
        self.declared: dict[str, str] = dict(declared) if declared else {}
        self.update(dict(*args, **kwargs))

    def entity_items(self) -> list[tuple[str, str]]:
        """Get the units of every identifier but the ones derived from math.

        The units of the entities, of the concentrations and of the time,
        without the units of the reactions and kinetic laws (`derived`), which
        a change of a simulation never sets and the contract of the units of a
        plan therefore leaves out.

        Returns:
            The identifiers and their units, in the order of `udict`.
        """
        return [(k, v) for k, v in self.udict.items() if k not in self.derived]

    def copy(self) -> UnitsInformation:
        """Get a copy with its own dicts and the registry of the original."""
        return UnitsInformation(
            dict(self.udict),
            self.ureg,
            unit_ids=self.unit_ids,
            declared=self.declared,
            derived=self.derived,
        )

    def __copy__(self) -> UnitsInformation:
        """Get a copy, see `copy`."""
        return self.copy()

    def __deepcopy__(self, memo: dict[int, Any]) -> UnitsInformation:
        """Get a deep copy, see `copy`.

        The dicts hold strings, the registry is shared: quantities of two
        registries cannot be combined.
        """
        clone = self.copy()
        memo[id(self)] = clone
        return clone

    def __getitem__(self, key: str) -> str:
        """Get item."""
        return self.udict[self._keytransform(key)]

    def __setitem__(self, key: str, value: str) -> None:
        """Set item."""
        self.udict[self._keytransform(key)] = value

    def __delitem__(self, key) -> None:
        """Delete item."""
        del self.udict[self._keytransform(key)]

    def __iter__(self) -> Iterator[str]:
        """Iterate over keys."""
        return iter(self.udict)

    def __len__(self) -> int:
        """Get length."""
        return len(self.udict)

    def _keytransform(self, key: str) -> str:
        """Transform key."""
        return key

    def __str__(self) -> str:
        """Get string."""
        items = [f"{k}: {self[k]}" for k in self.keys()]
        return "\n".join(items)

    @property
    def Q_(self):
        """Get quantity for generating quantities."""
        return self.ureg.Quantity

    def resolve_unit(self, unit: str) -> str:
        """Get a unit with every unit id of the model replaced by its expression.

        See `replace_unit_ids`, e.g. `mg_per_min/kg` is `(mg/min)/kg` and
        `mg_per_min` is `mg/min` for a model whose unit definition
        `mg_per_min` is a milligram per minute.

        Args:
            unit: a unit of pint and of the unit ids of the model.

        Returns:
            The unit in the units of pint.
        """
        return replace_unit_ids(unit, self.unit_ids)

    def quantity(self, value: Any, unit: str | PlainUnit | None = None) -> Quantity:
        """Create a quantity in a unit of pint and of the unit ids of the model.

        Every identifier of a unit string which is a unit id of the model is
        its expression, see `resolve_unit`, so `mg_per_min/kg` is a unit as
        well as `mg/min/kg`; a unit id wins over a unit of pint of the same
        name, the model defines what its id means. A unit of pint, e.g. the
        `units` of a quantity, is taken as it is.

        Args:
            value: the magnitude, a number or an array.
            unit: the unit, a string or a unit of pint, dimensionless without
                one.

        Returns:
            The quantity of the registry of the units information.

        Raises:
            UndefinedUnitError: for a unit which is neither a unit of pint nor
                a unit id of the model.
        """
        try:
            return self.ureg.Quantity(
                value, self.resolve_unit(unit) if isinstance(unit, str) else unit
            )
        except UndefinedUnitError as err:
            err.add_note(
                f"The unit '{unit}' is neither a unit of pint nor a unit id of "
                f"the model."
            )
            if note := international_unit_note(err):
                err.add_note(note)
            raise

    @staticmethod
    def from_sbml(
        sbml: str | Path, ureg: UnitRegistry | None = None
    ) -> UnitsInformation:
        """Get the units of a model of SBML, a file or the SBML itself.

        The units sbmlsim-core reads of the model, see `from_model_info`; a
        hierarchical model has the units of its flattened SBML.

        Args:
            sbml: the path of the SBML file or the SBML itself.
            ureg: the registry of the units, the one of the package by default.

        Returns:
            The units information.
        """
        # the model package imports this module
        from sbmlsim.model.model_sbml import _flat, model_info, read_sbml_file

        text = str(sbml)
        path: Path | None = None
        if not text.lstrip().startswith("<"):
            path = Path(text)
            text = read_sbml_file(path)
        flat, _ = _flat(text, str(path or "model"), path=path)
        return UnitsInformation.from_model_info(model_info(flat), ureg=ureg)

    @staticmethod
    def from_sbml_doc(
        doc: libsbml.SBMLDocument, ureg: UnitRegistry | None = None
    ) -> UnitsInformation:
        """Get the units of the model of a document of libsbml, see `from_sbml`.

        The document is written with libsbml and its units read as the ones of
        that SBML: the load of a model reads no document of libsbml.

        Args:
            doc: the document.
            ureg: the registry of the units, the one of the package by default.

        Returns:
            The units information.
        """
        return UnitsInformation.from_sbml(libsbml.writeSBMLToString(doc), ureg=ureg)

    sbml_uids: ClassVar[list[str]] = [
        "ampere",
        "farad",
        "joule",
        "lux",
        "radian",
        "volt",
        "avogadro",
        "celsius",
        "gram",
        "katal",
        "metre",
        "second",
        "watt",
        "becquerel",
        "gray",
        "kelvin",
        "mole",
        "siemens",
        "weber",
        "candela",
        "henry",
        "kilogram",
        "newton",
        "sievert",
        "coulomb",
        "hertz",
        "litre",
        "ohm",
        "steradian",
        "dimensionless",
        "item",
        "lumen",
        "pascal",
        "tesla",
    ]

    @staticmethod
    def from_model_info(
        info: Mapping[str, Any], ureg: UnitRegistry | None = None
    ) -> UnitsInformation:
        """Get the units of a model from what sbmlsim-core reads of it.

        `info` is the answer of `sbmlsim_core.model_info` (`modelinfo/1`): the
        units of the time and of every entity in the order sbmlsim sets them,
        by the unit ids they name, and the unit definitions of the model with
        their expressions, which are named here as `model_uid_dict` names them
        (a unit with a factor which is no prefix defined in the registry as
        `<id>_<hash>`, see `_define`), so the units are the ones of the
        registry; such a name is recorded with its expression and the name
        the SBML gives its unit definition (`unit_names` of the information,
        see `unit_definition_names`), which a reader sees instead of it
        (`short_unit`). The unit of a reaction is the unit libsbml derives for its
        kinetic law, which sbmlsim-core derives as its port of libsbml does
        (`derived`, the first unit definition of the same unit or the
        expression of the derived unit, the empty unit for a unit libsbml
        cannot determine).

        An entity without units or whose derived unit is no unit definition of
        the model is logged at the level `DEBUG`, and the model once at
        `INFO` with their number.

        Args:
            info: the information of the model.
            ureg: the registry of the units, the one of the package by default.

        Returns:
            The units information.
        """
        if ureg is None:
            ureg = _package_registry()
        uid_dict: dict[str, str] = dict(_static_unit_ids(ureg))
        names: Mapping[str, str] = info.get("unit_names", {})
        for uid, unit_str in info["unit_definitions"]:
            if not UnitsInformation._is_unit(unit_str, ureg):
                defined = UnitsInformation._define(uid, unit_str, ureg)
                if defined != uid:
                    _record_model_unit(defined, unit_str, names.get(uid))
                unit_str = defined
            uid_dict[uid] = unit_str

        def expression(uid: str) -> str:
            """Get the expression of a unit id, the id if the model lacks it."""
            return uid_dict.get(uid, uid)

        udict: dict[str, str] = {}
        derived: set[str] = set()
        for k, entry in enumerate(info["units"]):
            kind, key = entry["kind"], entry["key"]
            if kind == "uid":
                uid = entry["uid"]
                # the time, the first entry, has the expression of its unit id
                udict[key] = expression(uid) if (uid or k == 0) else ""
            elif kind == "quotient":
                udict[key] = Units.quotient(
                    expression(entry["substance"]), expression(entry["volume"])
                )
            elif kind == "text":
                udict[key] = entry["text"]
            else:
                derived.add(key)
                uid = entry["uid"]
                udict[key] = expression(uid) if uid else entry["text"]
        missing: list[str] = info["missing"]
        for key in missing:
            logger.debug("No units or a derived unit of no unit definition: '%s'", key)
        _log_missing(info["id"] or "", missing)
        return UnitsInformation(
            udict=udict,
            ureg=ureg,
            unit_ids=uid_dict,
            declared=dict(info["declared"]),
            derived=frozenset(derived),
        )

    @staticmethod
    def _is_unit(expression: str, ureg: UnitRegistry) -> bool:
        """Check whether an expression is a unit of pint without a factor."""
        try:
            ureg.parse_units(expression)
        except Exception:  # pint raises many types
            return False
        return True

    @staticmethod
    def _define(uid: str, expression: str, ureg: UnitRegistry) -> str:
        """Define a unit with a factor in the registry under a name of its own.

        The registry is shared by the models of the process, so the name of a
        unit is a function of the unit definition alone, never of the models
        loaded before, which a unit id of two models with different units
        made `uid` or `uid_<n>` by the order of their loads.

        Args:
            uid: the id of the unit definition.
            expression: the expression of the unit, with its factor.
            ureg: the registry.

        Returns:
            The name of the unit: `uid` if the registry knows it as the same
            unit (`_same_unit`), a unit of pint or one defined with
            `define_unit`, else `uid_<hash>`, the first `UNIT_HASH_LENGTH`
            hexadecimal digits of the SHA-256 of the expression, defined in the
            registry when it does not know it. A unit this defines in the
            registry of the package is recorded as a unit of the host, which
            the requests of sbmlsim-core (`scan/1`, `references/1`,
            `design/1`, `fitproblem/1`, the distributions) carry, see
            `host_units`: the description `model/2` of the compiler has no such
            name. A name the registry knows as the same unit is not recorded:
            the registry converts with its own definition, e.g. the `mmHg` of
            pint for a model which defines it as `133.32239 N/m^2`, which
            sbmlsim-core has as well and would refuse to define again as
            another number.

        Raises:
            ValueError: if the registry knows `uid_<hash>` as another unit.
        """
        quantity = ureg(expression)
        try:
            defined = ureg(uid)
        except Exception:  # pint raises many types
            defined = None
        if defined is not None and _same_unit(defined, quantity):
            return uid
        digest = hashlib.sha256(expression.encode("utf-8")).hexdigest()
        name = f"{uid}_{digest[:UNIT_HASH_LENGTH]}"
        try:
            defined = ureg(name)
        except Exception:  # pint raises many types
            ureg.define(f"{name} = {expression}")
            _record_host_unit(name, expression, ureg)
            return name
        if not _same_unit(defined, quantity):
            raise ValueError(
                f"The unit '{uid}' = '{expression}' cannot be defined as '{name}', "
                f"which is defined as {defined} already."
            )
        return name

    @staticmethod
    def normalize_changes(
        changes: dict[str, Quantity | float], uinfo: UnitsInformation
    ) -> dict[str, Quantity | float]:
        """Normalize the changes to the units of a model.

        A quantity is converted into the unit of its target, a number is in
        the unit of its target and becomes a quantity of it.

        Args:
            changes: target -> value, a quantity or a number.
            uinfo: the units of the model.

        Returns:
            target -> the value as a quantity in the unit of the target.

        Raises:
            ValueError: if a target has no unit in the model, i.e. is no
                entity of it, or a quantity cannot be converted into the unit
                of its target.
        """
        Q_ = uinfo.ureg.Quantity
        changes_normed = {}
        for key, item in changes.items():
            unit = uinfo.get(key)
            if unit is None:
                raise ValueError(
                    f"'{key}' has no unit in the model, it is no entity of the "
                    f"model and its change '{item}' cannot be applied."
                )
            if isinstance(item, Quantity):
                try:
                    item = item.to(unit or "dimensionless")
                except (DimensionalityError, UndefinedUnitError) as err:
                    raise ValueError(
                        f"The value '{item}' of '{key}' cannot be converted into "
                        f"the unit '{unit}' of the model: {err}"
                    ) from err
            else:
                logger.debug("A number is in the unit of the model: %s = %s", key, item)
                item = Q_(item, unit)

            changes_normed[key] = item

        return changes_normed


class Units:
    """The unit expressions of sbmlsim, which sbmlsim-core writes for a model."""

    @staticmethod
    def quotient(numerator: str, denominator: str) -> str:
        """Get the quotient of two unit expressions, with the brackets it needs.

        Args:
            numerator: expression of the numerator, e.g. `mmol`.
            denominator: expression of the denominator, e.g. `l` or `m^3`.

        Returns:
            The expression of the quotient, e.g. `mmol/l`. An empty expression
            is dimensionless: `item` over a dimensionless volume is `item`,
            not `item/`, which pint does not read.
        """

        def group(expression: str) -> str:
            simple = all(c.isalnum() or c in "_^." for c in expression)
            return expression if simple or _enclosed(expression) else f"({expression})"

        if not denominator.strip():
            return numerator
        if not numerator.strip():
            return f"1/{group(denominator)}"
        return f"{group(numerator)}/{group(denominator)}"


#: the number of hexadecimal digits of the SHA-256 of its expression which the
#: name of a unit with a factor of a model carries, see `UnitsInformation._define`
UNIT_HASH_LENGTH: Final = 8


def _log_missing(model_id: str, missing: list[str]) -> None:
    """Log the number of the entities of a model without units at `INFO`."""
    if missing:
        logger.info(
            "The model '%s' has %s entities without units or with a derived "
            "unit which is no unit definition, they are logged at DEBUG",
            model_id,
            len(missing),
        )


def _enclosed(expression: str) -> bool:
    """Check whether an expression is one pair of brackets around the rest."""
    if not (expression.startswith("(") and expression.endswith(")")):
        return False
    depth = 0
    for k, c in enumerate(expression):
        depth += {"(": 1, ")": -1}.get(c, 0)
        if depth == 0 and k < len(expression) - 1:
            return False
    return True


#: the units of the unit definitions of the models which the registry has under
#: a name of their own (`<id>_<hash>`, `UnitsInformation._define`): the name ->
#: the expression of the unit definition, see `short_unit`
_MODEL_UNITS: dict[str, str] = {}

#: the name of a unit of `_MODEL_UNITS` -> the names the SBML gives its unit
#: definitions (the attribute `name`), see `short_unit`
_MODEL_UNIT_NAMES: dict[str, frozenset[str]] = {}

_MODEL_UNITS_LOCK = threading.Lock()


def _record_model_unit(name: str, expression: str, sbml_name: str | None) -> None:
    """Record a unit of a model which the registry has under a name of its own.

    Args:
        name: the name of the unit in the registry, `<id>_<hash>`.
        expression: the expression of its unit definition, with its factor.
        sbml_name: the name the SBML gives the unit definition, `None` for none.
    """
    with _MODEL_UNITS_LOCK:
        _MODEL_UNITS[name] = expression
        if sbml_name:
            known = _MODEL_UNIT_NAMES.get(name, frozenset())
            _MODEL_UNIT_NAMES[name] = known | {sbml_name}


#: the list of the unit definitions of an SBML, see `unit_definition_names`
_UNIT_DEFINITIONS = re.compile(
    r"<(?:[\w.-]+:)?listOfUnitDefinitions\b.*?</(?:[\w.-]+:)?listOfUnitDefinitions\s*>",
    re.DOTALL,
)

#: the start tag of a unit definition and its attributes
_UNIT_DEFINITION = re.compile(r"<(?:[\w.-]+:)?unitDefinition\b([^>]*)>")

#: an attribute of a start tag, its value in double or single quotes
_ATTRIBUTE = re.compile(r"""([\w.:-]+)\s*=\s*(?:"([^"]*)"|'([^']*)')""")


def unit_definition_names(sbml: str) -> dict[str, str]:
    """Get the names of the unit definitions of an SBML by their ids.

    The attribute `name` of every unit definition which has one, read from the
    start tags of its list of unit definitions (the load of a model parses its
    SBML in sbmlsim-core, whose information of a model has no names of its unit
    definitions), the references of characters resolved and the whitespace
    collapsed. A name of another namespace (an attribute with a prefix) is
    none.

    Args:
        sbml: the SBML.

    Returns:
        The id of every unit definition which has a name -> its name.
    """
    names: dict[str, str] = {}
    for section in _UNIT_DEFINITIONS.finditer(sbml):
        for tag in _UNIT_DEFINITION.finditer(section.group()):
            attributes = {
                m.group(1): html.unescape(
                    m.group(2) if m.group(2) is not None else m.group(3)
                )
                for m in _ATTRIBUTE.finditer(tag.group(1))
            }
            uid = attributes.get("id", "").strip()
            name = " ".join(attributes.get("name", "").split())
            if uid and name:
                names[uid] = name
    return names


#: the significant digits of the factor of a unit of a model which `short_unit`
#: writes as a number
FACTOR_DIGITS: Final = 6


def short_unit(unit: str | PlainUnit | None) -> str:
    """Get the text a reader sees for a unit: the short form of pint, e.g. `ng/ml`.

    It is the one rule of the text of a unit in a label, an axis, a payload of
    a panel, a report or a figure; the unit itself (its name in the registry)
    stays what is computed with. A unit of pint is its short form
    (`nanogram / milliliter` is `ng/ml`, `hr` is `h`), a unit id of a model
    with a prefix of pint its expression (`mg/min`). A unit definition of a
    model whose factor is no prefix is a unit of the registry of the name
    `<id>_<hash>` (`UnitsInformation._define`), which no reader sees:

    - the unit alone is the name the SBML gives its unit definition, e.g.
      `ml/min/1.73 m2`, when it has one and every model of the process which
      defines it gives it the same name;
    - else, and in a product with other units, its expression: the factor of
      the unit definition as a number of `FACTOR_DIGITS` significant digits
      before the short form of pint of its units, e.g. `0.000578035 l/m²/min`,
      the definition as the model states it, with the symbols of pint and
      without a prefix chosen for the factor, so the text is the unit and
      reads the same everywhere.

    Args:
        unit: the unit as a result keeps it, a text or a unit of pint.

    Returns:
        The text, empty for no unit and for a dimensionless one, and the unit
        as given if pint does not parse it as a unit, e.g. one with a factor
        or a unit of a model only.
    """
    if unit is None:
        return ""
    text = str(unit)
    if not text.strip():
        return ""
    if _MODEL_UNITS:
        model_units = [n for n in unit_identifiers(text) if n in _MODEL_UNITS]
        if model_units:
            return _model_unit_text(text.strip(), model_units)
    try:
        parsed = unit if isinstance(unit, PlainUnit) else ureg.Unit(text)
        # the short form of dimensionless is empty
        return f"{parsed:~P}"
    except PintError, ValueError, TypeError, AttributeError, TokenError:
        return text


def _model_unit_text(text: str, model_units: list[str]) -> str:
    """Get the text of a unit which names units of models, see `short_unit`."""
    if model_units == [text]:
        names = _MODEL_UNIT_NAMES.get(text, frozenset())
        if len(names) == 1:
            return next(iter(names))
    expanded = replace_unit_ids(text, {n: _MODEL_UNITS[n] for n in model_units})
    try:
        quantity = ureg(expanded)
        if isinstance(quantity, PlainQuantity):
            magnitude, units = float(quantity.magnitude), f"{quantity.units:~P}"
        else:
            magnitude, units = float(quantity), ""
    except PintError, ValueError, TypeError, AttributeError, TokenError:
        return text
    if magnitude == 1.0:
        return units
    number = f"{magnitude:.{FACTOR_DIGITS}g}"
    return f"{number} {units}" if units else number


def unit_label(name: str, unit: str | None) -> str:
    """Get the label of a quantity, with ` [unit]` in its short form only for a unit.

    Args:
        name: the name of the quantity.
        unit: its unit, see `short_unit`.

    Returns:
        The label, e.g. `cp [ng/ml]`, or the name without a unit.
    """
    text = short_unit(unit)
    return f"{name} [{text}]" if text else name
