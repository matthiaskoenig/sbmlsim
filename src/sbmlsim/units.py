"""Manage units and units conversions.

Used for model and data unit conversions.
"""

from __future__ import annotations

import hashlib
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
from dataclasses import dataclass
from pathlib import Path
from tokenize import TokenError
from typing import Any, ClassVar, Final

import libsbml
import numpy as np
from sbmlutils.io import read_sbml

# Disable Pint's old fallback behavior (must come before importing Pint)
os.environ["PINT_ARRAY_PROTOCOL_FALLBACK"] = "0"

import pint
from pint import UnitRegistry
from pint.errors import DimensionalityError, PintError, UndefinedUnitError
from pint.facets.plain import PlainQuantity, PlainUnit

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


def host_units(text: str) -> dict[str, str]:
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

    Args:
        text: the request as JSON text, or the text of a unit.

    Returns:
        The name and the expression of every unit it needs.
    """
    if not _HOST_UNITS:
        return {}
    prefixes = _package_registry()._prefixes
    named = _named_units(" ".join(_unit_texts_of(text)), prefixes)
    needed: set[str] = set()
    # the later definitions may name the earlier ones, never the other way
    for name in reversed(_HOST_UNITS):
        if name in named:
            needed.add(name)
            named |= _named_units(_HOST_UNITS[name], prefixes)
    return {n: e for n, e in _HOST_UNITS.items() if n in needed}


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
    elif isinstance(value, list):
        for item in value:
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


def core_unit_names(
    unit_definitions: Mapping[str, str],
    unit_ids: Mapping[str, str],
    ureg: UnitRegistry | None = None,
) -> dict[str, str]:
    """Get the names sbmlsim gives the units sbmlsim-core names otherwise.

    The description `model/2` of sbmlsim-core names a unit definition with a
    factor which is no prefix by its id, or `<id>_<n>` where pint has the id
    as another unit, and carries its expression (`unit_definitions`), which
    holds for that model alone. sbmlsim defines such a unit in the registry
    of the package, shared by the models of the process, under the name
    `<id>_<hash>` (`UnitsInformation._define`), so the units of an answer of
    sbmlsim-core, e.g. of a scan or of the references, are renamed with these
    names before they are read with the registry.

    Args:
        unit_definitions: the `unit_definitions` of the description, the name
            of sbmlsim-core to the expression of the unit.
        unit_ids: the unit ids of the model to their expression in sbmlsim,
            `UnitsInformation.unit_ids`.
        ureg: the registry of the units, the one of the package by default.

    Returns:
        The name of sbmlsim-core to the name of sbmlsim, for every unit they
        name otherwise; a unit of no unit id of the same unit is left out.
    """
    if ureg is None:
        ureg = _package_registry()
    names: dict[str, str] = {}
    for name, expression in unit_definitions.items():
        candidates = [name] if name in unit_ids else []
        candidates += [
            uid for uid in unit_ids if re.fullmatch(rf"{re.escape(uid)}_\d+", name)
        ]
        try:
            quantity = ureg(expression)
        except Exception:  # pint raises many types
            continue
        for uid in candidates:
            renamed = unit_ids[uid]
            try:
                same = _same_unit(ureg(renamed), quantity)
            except Exception:  # pint raises many types
                same = False
            if same:
                if renamed != name:
                    names[name] = renamed
                break
    return names


def _package_registry() -> UnitRegistry:
    """Get the unit registry of the package, for a function with a `ureg` argument."""
    return ureg


#: the predefined unit of a compartment of SBML Level 1 and 2 without units,
#: by its spatial dimensions
_COMPARTMENT_UNITS: dict[int, str] = {3: "volume", 2: "area", 1: "length"}


def _time_units(model: libsbml.Model) -> str:
    """Get the unit id of the time of a model.

    Level 1 and 2 have no `timeUnits`, the time is in the predefined unit
    `time`, which a unit definition `time` redefines.
    """
    if model.getLevel() < 3:
        return "time"
    return model.getTimeUnits()


def _substance_units(species: libsbml.Species) -> str:
    """Get the unit id of the amount of a species, empty without one.

    A species of Level 1 and 2 without `substanceUnits` is in the predefined
    unit `substance`.
    """
    uid: str = species.getSubstanceUnits()
    if not uid and species.getLevel() < 3:
        return "substance"
    return uid


def _compartment_units(compartment: libsbml.Compartment) -> str:
    """Get the unit id of the size of a compartment, empty without one.

    A compartment of Level 1 and 2 without `units` is in the predefined unit of
    its spatial dimensions, `volume`, `area` or `length`; one of zero
    dimensions has no size.
    """
    uid: str = compartment.getUnits()
    if not uid and compartment.getLevel() < 3:
        dimensions = compartment.getSpatialDimensionsAsDouble()
        return _COMPARTMENT_UNITS.get(int(dimensions), "")
    return uid


def _spatial_size_units(
    species: libsbml.Species, compartment: libsbml.Compartment
) -> str:
    """Get the unit id of the size a species is a concentration per.

    It is the `spatialSizeUnits` of the species (Level 2 Version 1 and 2) or
    else the unit of its compartment.
    """
    if species.getLevel() == 2 and species.isSetSpatialSizeUnits():
        return species.getSpatialSizeUnits()
    return _compartment_units(compartment)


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
        self._udict: UdictType = udict
        #: the units derived from the math of the model which are not derived
        #: yet, see `from_sbml_doc` and `_derive`
        self._pending: _PendingUnits | None = None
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

    @property
    def udict(self) -> UdictType:
        """Get the unit of every identifier, an expression of pint.

        The units derived from the math of a model are derived at the first
        read of all of them, see `from_sbml_doc`.
        """
        self._derive()
        return self._udict

    @udict.setter
    def udict(self, udict: UdictType) -> None:
        """Set the unit of every identifier."""
        self._pending = None
        self._udict = udict

    def _derive(self) -> None:
        """Derive the units of the math of the model which are not derived yet."""
        if self._pending is None:
            return
        with _DERIVING:
            pending = self._pending
            if pending is not None:
                self._udict = pending.derived()
                self._pending = None

    def entity_items(self) -> list[tuple[str, str]]:
        """Get the units of every identifier but the ones derived from math.

        The units of the entities, of the concentrations and of the time,
        without deriving the units of the reactions and kinetic laws
        (`derived`), which a change of a simulation never sets and the
        contract of the units of a plan therefore leaves out.

        Returns:
            The identifiers and their units, in the order of `udict`.
        """
        return [(k, v) for k, v in self._udict.items() if k not in self.derived]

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
        """Get item, deriving the units of math for an id whose unit is derived."""
        key = self._keytransform(key)
        if self._pending is not None and key in self.derived:
            self._derive()
        return self._udict[key]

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
        """Get pint UnitsInformation for model."""
        doc: libsbml.SBMLDocument = read_sbml(sbml)
        return UnitsInformation.from_sbml_doc(doc, ureg=ureg)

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
    def model_uid_dict(model: libsbml.Model, ureg: UnitRegistry) -> dict[str, str]:
        """Get the expression of every unit id a model can use.

        The expression is a unit pint parses: the id itself for a unit kind of
        SBML pint knows and for a unit definition whose id pint parses as the
        same unit, the expression of the unit definition (`Units.udef_to_str`)
        otherwise. The registry gets a definition only for a unit definition
        with a factor which is no prefix, e.g. the 133.322 of a mmHg, which
        pint cannot parse: `_define` defines it under the name `<id>_<hash>`
        of the id and its expression, unless pint knows the id as the same
        unit, so the name does not depend on the models loaded before, and
        the definition holds for the whole process, also for `sbmlsim.Q`.

        Args:
            model: the model.
            ureg: the registry the expressions are checked with.

        Returns:
            unit id -> expression.
        """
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

        udef: libsbml.UnitDefinition
        for udef in model.getListOfUnitDefinitions():
            uid = udef.getId()
            unit_str = Units.udef_to_str(udef)
            if not UnitsInformation._is_unit(unit_str, ureg):
                # a factor which is no prefix, e.g. the 133.322 of a mmHg: pint
                # has no unit for it, so it is defined, under a name which no
                # other definition uses
                unit_str = UnitsInformation._define(uid, unit_str, ureg)
            logger.debug("%s = %s", uid, unit_str)
            uid_dict[uid] = unit_str

        return uid_dict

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
    def from_sbml_doc(
        doc: libsbml.SBMLDocument,
        ureg: UnitRegistry | None = None,
        *,
        sbml: str | None = None,
    ) -> UnitsInformation:
        """Get pint UnitsInformation for model in document.

        The units information has the unit ids of the model, see
        `model_uid_dict`, which `UnitsInformation.quantity` resolves.

        In SBML Level 1 and 2 an entity without units has the predefined unit
        of its kind, which a unit definition of the same id redefines: the
        time `time`, a species `substance` and a compartment `volume`, `area`
        or `length` by its spatial dimensions (none for zero dimensions); the
        concentration of a species is per the `spatialSizeUnits` of the
        species (Level 2 Version 1 and 2) or the units of its compartment.
        Level 3 has no predefined units, its entities have the units they set.

        The unit of a reaction is the unit libsbml derives for its kinetic
        law (`derived`), read from a copy of the document with every call of a
        function definition expanded (`_without_function_calls`). With the
        text of the document, `sbml`, these units are derived at their first
        read (`udict`, the item of such an id, an iteration): libsbml derives
        the units of every math of a model at once (0.5 s of the 1.6 s of the
        load of BIOMD0000000470, 3.6 s of 4.4 s of the perfusion model of
        pkdb_models), which a model whose reactions no selection reads never
        needs. The document they are derived from is the one
        `sbmlsim.model.symbols.read_document` gives for the text in the thread
        which reads them, so a document is never shared between threads, and
        the units are the ones of the document given.

        An entity without units, i.e. the time without time units, a species
        without the units of its substance or its compartment, or an entity
        whose derived unit is no unit definition of the model, is logged at
        the level `DEBUG`, and the model once at `INFO` with their number
        (the derived ones when they are derived).

        Args:
            doc: the document.
            ureg: the registry of the units, the one of the package by default.
            sbml: the text the document was read from, which defers the units
                derived from math to their first read.

        Raises:
            ValueError: if the document has no model.
        """
        if ureg is None:
            ureg = _package_registry()

        # create sid to unit mapping
        model: libsbml.Model = doc.getModel()
        if not model:
            raise ValueError(f"No model found in SBMLDocument: {doc}")
        if sbml is None:
            # the derived units are read from a copy without function calls,
            # which is kept while its elements are used
            expanded = _without_function_calls(doc)
            if expanded is not None:
                doc = expanded
                model = doc.getModel()

        uid_dict: dict[str, str] = UnitsInformation.model_uid_dict(model, ureg=ureg)
        # the unit definitions of the model, which a derived unit is matched with
        signatures = tuple(
            (udef.getId(), unit_signature(udef))
            for udef in model.getListOfUnitDefinitions()
        )
        entries, declared, missing = _unit_entries(model, uid_dict)
        pending = _PendingUnits(
            sbml=sbml,
            entries=tuple(entries),
            unit_ids=uid_dict,
            signatures=signatures,
            model_id=model.getId(),
        )
        derived = frozenset(sid for sid, unit in entries if unit is None)
        if sbml is None:
            udict, missing_derived = pending.units(model)
            _log_missing(model.getId(), [*missing, *missing_derived])
            return UnitsInformation(
                udict=udict,
                ureg=ureg,
                unit_ids=uid_dict,
                declared=declared,
                derived=derived,
            )
        _log_missing(model.getId(), missing)
        uinfo = UnitsInformation(
            udict={sid: unit for sid, unit in entries if unit is not None},
            ureg=ureg,
            unit_ids=uid_dict,
            declared=declared,
            derived=derived,
        )
        if derived:
            uinfo._pending = pending
        return uinfo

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
    """Units class.

    Container for unit related functionality.
    Allows to read the unit information from SBML models and provides
    helpers for the unit conversion.
    """

    #: the symbols of the unit kinds of SBML in pint, a kind which is not
    #: listed is written with its name
    _symbols: ClassVar[dict[str, str]] = {
        "kilogram": "kg",
        "gram": "g",
        "metre": "m",
        "meter": "m",
        "second": "s",
        "mole": "mol",
        "litre": "l",
        "liter": "l",
        "katal": "kat",
        "dimensionless": "",
    }

    #: the SI prefixes of the scales of a unit
    _prefixes: ClassVar[dict[int, str]] = {
        9: "G",
        6: "M",
        3: "k",
        2: "h",
        1: "da",
        -1: "d",
        -2: "c",
        -3: "m",
        -6: "u",
        -9: "n",
        -12: "p",
        -15: "f",
    }

    #: the names of the multiples of a second
    _seconds: ClassVar[dict[float, str]] = {
        60.0: "min",
        3600.0: "hr",
        86400.0: "day",
        604800.0: "week",
    }

    @staticmethod
    def _avogadro(u: libsbml.Unit) -> float:
        """Get the Avogadro constant of the document of a unit of kind avogadro.

        Level 3 Version 1 defines it as 6.02214179e23, Version 2 as the exact
        value of the SI, 6.02214076e23.
        """
        return 6.02214076e23 if u.getVersion() >= 2 else 6.02214179e23

    @staticmethod
    def _is_celsius(udef: libsbml.UnitDefinition) -> bool:
        """Check whether a unit definition is the temperature in degrees Celsius.

        The unit kind celsius of SBML Level 2 Version 1 is the temperature on
        the Celsius scale, `T [K] = T [°C] + 273.15`, which pint has as `degC`:
        a definition of the kind alone, of the exponent, multiplier and scale
        of one and no offset. Any other definition with the kind is a step of
        the scale, see `_unit_to_str`.
        """
        if udef.getNumUnits() != 1:
            return False
        u: libsbml.Unit = udef.getUnit(0)
        return (
            libsbml.UnitKind_toString(u.getKind()) == CELSIUS
            and u.getExponentAsDouble() == 1.0
            and u.getMultiplier() == 1.0
            and u.getScale() == 0
            and u.getOffset() == 0.0
        )

    @classmethod
    def _unit_to_str(cls, u: libsbml.Unit) -> str:
        """Format a unit of a unit definition without the sign of its exponent.

        Args:
            u: the unit, `(multiplier * 10^scale * kind)^exponent`.

        Returns:
            The unit with the prefix and the name of pint where there is one,
            e.g. `mmol`, `min` or `mm^2`, a product with the multiplier and
            the power of ten otherwise. Empty for a dimensionless unit.
        """
        kind = libsbml.UnitKind_toString(u.getKind())
        symbol = cls._symbols.get(kind, kind)
        multiplier = u.getMultiplier()
        if kind == "avogadro":
            # the dimensionless count of the specification, the constant of
            # the level and version of the document; it is no pint unit name
            symbol = ""
            multiplier *= cls._avogadro(u)
        elif kind == CELSIUS:
            # in a product, a power or with a factor a degree Celsius is a
            # step of its scale, the size of a kelvin, as pint reads `degC/min`;
            # alone it is the temperature on that scale (`udef_to_str`)
            symbol = "delta_degC"
        scale = u.getScale()
        exponent = abs(u.getExponentAsDouble())

        if not symbol and _isclose(multiplier, 1.0) and scale == 0:
            return ""

        # a multiplier which is a power of ten is a scale, e.g. 0.001 * mole
        value = multiplier * 10.0**scale
        power = np.log10(value) if value > 0 else np.nan
        if np.isfinite(power) and _isclose(power, round(power), atol=1e-9):
            scale, multiplier = round(power), 1.0

        name: str
        factor = ""
        seconds = (
            cls._seconds.get(round(multiplier * 10.0**scale, 9))
            if kind == "second"
            else None
        )
        if seconds is not None:
            name = seconds
        else:
            if scale == 0:
                # the factor of a dimensionless unit multiplies `dimensionless`,
                # e.g. `0.0174532925199433*dimensionless` of a degree, and not
                # nothing, which pint does not read
                name = symbol or "dimensionless"
            elif (
                scale in cls._prefixes and kind not in ("kilogram", CELSIUS) and symbol
            ):
                name = f"{cls._prefixes[scale]}{symbol}"
            elif kind == "kilogram" and scale + 3 in cls._prefixes:
                name = f"{cls._prefixes[scale + 3]}g" if scale + 3 else "g"
            else:
                name = f"10^{scale}*{symbol}" if symbol else f"10^{scale}"
            if not _isclose(multiplier, 1.0):
                factor = f"{multiplier}*"

        term = f"{factor}{name}"
        compound = "*" in term
        if _isclose(exponent, 1.0):
            return f"({term})" if compound else term
        exponent_str = f"{exponent:g}"
        return f"({term})^{exponent_str}" if compound else f"{term}^{exponent_str}"

    @classmethod
    def udef_to_str(cls, udef: libsbml.UnitDefinition) -> str:
        """Format SBML unitDefinition as string.

        Units have the general format
            (multiplier * 10^scale *ukind)^exponent
            (m * 10^s *k)^e

        The string is a unit pint parses, with the prefixes and names of pint
        where there are some, e.g. `mmol/min` for a millimole per minute.

        Returns the string "None" in case no UnitDefinition was provided.
        """
        if udef is None:
            return "None"

        # order the unit definition
        libsbml.UnitDefinition.reorder(udef)
        if cls._is_celsius(udef):
            return "degC"

        # collect formated nominators and denominators
        nom: list[str] = []
        denom: list[str] = []
        for u in udef.getListOfUnits():
            term = cls._unit_to_str(u)
            if not term:
                continue
            if u.getExponentAsDouble() >= 0.0:
                nom.append(term)
            else:
                denom.append(term)

        nom_str = " * ".join(nom)
        denom_str = " * ".join(denom)
        if len(denom) > 1:
            denom_str = f"({denom_str})"
        if nom_str and denom_str:
            return f"{nom_str}/{denom_str}"
        if nom_str:
            return nom_str
        if denom_str:
            return f"1/{denom_str}"
        return ""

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

#: the relative tolerance of the factors of two units which `unit_signature`
#: counts as equal
UNIT_FACTOR_RTOL = 1e-12

UnitSignature = tuple[tuple[tuple[int, float], ...], float]


def unit_signature(udef: libsbml.UnitDefinition) -> UnitSignature:
    """Get the base units of a unit definition with their exponents and its factor.

    The units of one kind are merged, their exponents summed (a kind whose
    exponents cancel is left out), and the multipliers and scales of all units
    are one factor, `prod((multiplier * 10**scale) ** exponent)`. Two unit
    definitions with the same signature are the same unit.

    It replaces `libsbml.UnitDefinition.areIdentical`, which keeps memory on
    every call for a unit with a multiplier other than 1 (libsbml 5.21.2,
    sbmlteam/libsbml#503): about 13 MB per model when the derived units of a
    model are matched with its unit definitions. Unlike `areIdentical` the
    same factor written as a multiplier or as a scale is the same unit.

    Args:
        udef: the unit definition.

    Returns:
        The kinds with their exponents, sorted by kind, and the factor.
    """
    exponents: dict[int, float] = {}
    factor = 1.0
    for k in range(udef.getNumUnits()):
        unit: libsbml.Unit = udef.getUnit(k)
        exponent = unit.getExponentAsDouble()
        try:
            factor *= (unit.getMultiplier() * 10.0 ** unit.getScale()) ** exponent
        except ArithmeticError:
            # a unit libsbml cannot determine, e.g. `S^n` of a parameter `n` of
            # a kinetic law of level 2, has the exponent `-2^31` and the
            # multiplier 0 (libsbml 5.21.2), whose factor is no number and
            # matches no unit definition
            factor = math.nan
        kind = unit.getKind()
        if kind == libsbml.UNIT_KIND_DIMENSIONLESS:
            continue
        exponents[kind] = exponents.get(kind, 0.0) + exponent
    kinds = tuple(sorted((kind, e) for kind, e in exponents.items() if e != 0.0))
    return kinds, factor


def _isclose(a: float, b: float, rtol: float = 1e-05, atol: float = 1e-08) -> bool:
    """Get `numpy.isclose` of two numbers, computed with the floats of python.

    The same comparison in binary64, `|a - b| <= atol + rtol * |b|` for a
    finite `b`, or `a == b`, without the arrays numpy makes of two numbers,
    which took a fifth of the units of a large model (4836 calls for
    BIOMD0000000470).
    """
    return (abs(a - b) <= atol + rtol * abs(b) and math.isfinite(b)) or a == b


#: the type codes of the elements which `Model.getElementBySId` finds by their
#: id, the elements of the namespace of the SIds of a model which
#: `UnitsInformation.from_sbml_doc` reads: a local parameter or a unit
#: definition has an id of its own namespace, which it does not find
_SID_TYPES: Final[frozenset[int]] = frozenset(
    {
        libsbml.SBML_COMPARTMENT,
        libsbml.SBML_SPECIES,
        libsbml.SBML_PARAMETER,
        libsbml.SBML_REACTION,
        libsbml.SBML_SPECIES_REFERENCE,
        libsbml.SBML_MODIFIER_SPECIES_REFERENCE,
    }
)


#: the types of the elements which `Model.getElementBySId` gives as the only
#: element of their id, see `_ElementsBySId`
_SID_OWN_TYPES: Final[frozenset[int]] = _SID_TYPES | {
    libsbml.SBML_FUNCTION_DEFINITION,
    libsbml.SBML_EVENT,
}

#: the types of the elements whose id is no SId of the model, which
#: `Model.getElementBySId` never gives, see `_ElementsBySId`
_NO_SID_TYPES: Final[frozenset[int]] = frozenset(
    {libsbml.SBML_LOCAL_PARAMETER, libsbml.SBML_UNIT_DEFINITION}
)


#: the lock of the derivation of the units of math of every units information,
#: see `UnitsInformation._derive`
_DERIVING: Final[threading.Lock] = threading.Lock()


def _log_missing(model_id: str, missing: list[str]) -> None:
    """Log the number of the entities of a model without units at `INFO`."""
    if missing:
        logger.info(
            "The model '%s' has %s entities without units or with a derived "
            "unit which is no unit definition, they are logged at DEBUG",
            model_id,
            len(missing),
        )


def _unit_entries(
    model: libsbml.Model, uid_dict: Mapping[str, str]
) -> tuple[list[tuple[str, str | None]], dict[str, str], list[str]]:
    """Get the units of the entities of a model, the derived ones as `None`.

    The units of `UnitsInformation.from_sbml_doc` in the order it sets them:
    the time, then the ids of the model in the order of
    `getAllElementIdList`, a species with its concentration, a compartment, a
    parameter, and a reaction with a kinetic law or another element with a
    derived unit, whose unit is derived from math by `_PendingUnits`.

    Args:
        model: the model.
        uid_dict: the unit ids of the model, see
            `UnitsInformation.model_uid_dict`.

    Returns:
        The id and its unit, `None` for a unit derived from math, in their
        order; the unit ids the parameters and compartments declare; the ids
        without units.
    """

    def expression(uid: str) -> str:
        """Get the expression of a unit id, the id if the model lacks it."""
        return uid_dict.get(uid, uid)

    entries: list[tuple[str, str | None]] = []
    declared: dict[str, str] = {}
    missing: list[str] = []
    time_uid: str = _time_units(model)
    if time_uid:
        entries.append(("time", expression(time_uid)))
    if not time_uid:
        logger.debug("No time units defined for 'time', falling back to 'second'")
        missing.append("time")
        entries.append(("time", "second"))

    # get all objects in model
    if not model.isPopulatedAllElementIdList():
        model.populateAllElementIdList()
    sid_list: libsbml.IdList = model.getAllElementIdList()
    element_of = _ElementsBySId(model)

    for k in range(sid_list.size()):
        sid = sid_list.at(k)
        element: libsbml.SBase | None = element_of(sid)
        if element:
            # in case of reactions we have to derive units from the kinetic law
            if isinstance(element, libsbml.Reaction):
                if element.isSetKineticLaw():
                    element = element.getKineticLaw()
                else:
                    continue

            # for species the amount and concentration units have to be added
            if isinstance(element, libsbml.Species):
                # amount units
                substance_uid = _substance_units(element)
                entries.append(
                    (sid, expression(substance_uid) if substance_uid else "")
                )

                compartment: libsbml.Compartment = model.getCompartment(
                    element.getCompartment()
                )
                volume_uid = _spatial_size_units(element, compartment)

                # store concentration
                if substance_uid and volume_uid:
                    entries.append(
                        (
                            f"[{sid}]",
                            Units.quotient(
                                expression(substance_uid), expression(volume_uid)
                            ),
                        )
                    )
                elif not substance_uid:
                    logger.debug(
                        "Substance unit missing, undefined concentration unit "
                        "for '[%s]'",
                        sid,
                    )
                    missing.append(f"[{sid}]")
                    entries.append((f"[{sid}]", ""))
                elif not volume_uid:
                    logger.debug(
                        "Volume unit missing, undefined concentration unit for '[%s]'",
                        sid,
                    )
                    missing.append(f"[{sid}]")
                    entries.append((f"[{sid}]", ""))

            elif isinstance(element, libsbml.Compartment):
                uid_element = _compartment_units(element)
                entries.append((sid, expression(uid_element) if uid_element else ""))
                if uid_element:
                    declared[sid] = uid_element
            elif isinstance(element, libsbml.Parameter):
                uid_element = element.getUnits()
                entries.append((sid, expression(uid_element) if uid_element else ""))
                if uid_element:
                    declared[sid] = uid_element
            else:
                # derived from math, see `_PendingUnits`
                entries.append((sid, None))

        else:
            # check if sid is a unit
            udef = model.getUnitDefinition(sid)
            if udef is None:
                # elements in packages
                logger.debug("No element found for id '%s'", sid)
    return entries, declared, missing


@dataclass(frozen=True)
class _PendingUnits:
    """The units of a model with the ones derived from math still to derive.

    See `UnitsInformation.from_sbml_doc`.

    Attributes:
        sbml: the text of the document, which the units are derived from;
            `None` for units derived at once.
        entries: the id and its unit in their order, `None` for a unit
            derived from math, see `_unit_entries`.
        unit_ids: the unit ids of the model and their expressions.
        signatures: the unit definitions of the model, which a derived unit
            is matched with, see `unit_signature`.
        model_id: the id of the model, which a message names.
    """

    sbml: str | None
    entries: tuple[tuple[str, str | None], ...]
    unit_ids: Mapping[str, str]
    signatures: tuple[tuple[str, UnitSignature], ...]
    model_id: str

    def units(self, model: libsbml.Model) -> tuple[UdictType, list[str]]:
        """Get the units with the ones derived from the math of a model.

        Args:
            model: the model the units are derived from, of a copy of the
                document without calls of function definitions.

        Returns:
            The units in their order and the ids whose derived unit is no unit
            definition of the model.
        """
        element_of = _ElementsBySId(model)
        udict: UdictType = {}
        missing: list[str] = []
        for sid, unit in self.entries:
            if unit is not None:
                udict[sid] = unit
                continue
            element: libsbml.SBase | None = element_of(sid)
            if isinstance(element, libsbml.Reaction):
                element = element.getKineticLaw()
            if element is None:
                continue
            udef: libsbml.UnitDefinition = element.getDerivedUnitDefinition()
            if udef is None:
                continue
            # find the correct unit definition
            uid = _matching_unit_definition(udef, list(self.signatures))
            if uid:
                udict[sid] = self.unit_ids.get(uid, uid)
            else:
                udict[sid] = Units.udef_to_str(udef)
                logger.debug(
                    "DerivedUnit of '%s' not in UnitDefinitions: '%s'",
                    sid,
                    udict[sid],
                )
                missing.append(sid)
        return udict, missing

    def derived(self) -> UdictType:
        """Get the units with the ones derived from math, from the text of the document.

        The document is the one `sbmlsim.model.symbols.read_document` gives
        for the text in this thread, its units derived from its copy without
        calls of function definitions.
        """
        # the model package imports this module
        from sbmlsim.model.symbols import read_document

        doc: libsbml.SBMLDocument = read_document(str(self.sbml))
        expanded = _without_function_calls(doc)
        model: libsbml.Model = (expanded if expanded is not None else doc).getModel()
        udict, missing = self.units(model)
        _log_missing(self.model_id, missing)
        return udict


def _all_elements(model: libsbml.Model) -> Iterator[Any]:
    """Get every element of a model, in the order of `getListOfAllElements`.

    The list is a linked list, whose item `k` python reads by walking `k`
    links, so iterating it takes a time quadratic in its length (0.12 s of
    the 9669 elements of BIOMD0000000470); its first item is taken off it
    instead, which gives the same elements in the same order.
    """
    elements: libsbml.SBaseList = model.getListOfAllElements()
    while elements.getSize():
        yield elements.remove(0)


class _ElementsBySId:
    """The elements of a model by their SId, what `Model.getElementBySId` gives.

    `Model.getElementBySId` walks the elements of the model for every id, so
    looking up every id of a model takes a time quadratic in its size, 0.57 s
    of the units of the 3995 ids of BIOMD0000000470. The elements are read
    once instead: an id which exactly one element of the model has, a
    compartment, a species, a parameter, a reaction, a species reference, a
    function definition or an event (`_SID_TYPES`, `_SID_OWN_TYPES`), is that
    element, which `Model.getElementBySId` finds as the only one of its id; an
    id which only local parameters or unit definitions have, which are no
    SIds of the model, is none (`_NO_SID_TYPES`, 0.52 s of the 2028 local
    parameters of BIOMD0000000497); any other id, e.g. an id two elements
    share, a parameter of a kinetic law of level 2 or an id of an element of a
    package, is looked up with `Model.getElementBySId` once.
    """

    def __init__(self, model: libsbml.Model) -> None:
        """Read the elements of a model with an id."""
        self._model = model
        unique: dict[str, libsbml.SBase | None] = {}
        # the ids which only local parameters or unit definitions have
        absent: set[str] = set()
        seen: set[str] = set()
        for element in _all_elements(model):
            if not element.isSetId():
                continue
            sid: str = element.getId()
            code: int = element.getTypeCode()
            first = sid not in seen
            seen.add(sid)
            if code in _NO_SID_TYPES:
                if first:
                    absent.add(sid)
            else:
                absent.discard(sid)
            # an id of two elements is looked up, see `__call__`, and so is a
            # parameter of a kinetic law of level 2
            unique[sid] = (
                element
                if first
                and code in _SID_OWN_TYPES
                and element.getAncestorOfType(libsbml.SBML_KINETIC_LAW) is None
                else None
            )
        self._unique = unique
        self._absent: frozenset[str] = frozenset(absent)
        self._looked_up: dict[str, libsbml.SBase | None] = {}

    def __call__(self, sid: str) -> libsbml.SBase | None:
        """Get the element `Model.getElementBySId` gives for an id."""
        element = self._unique.get(sid)
        if element is not None or sid in self._absent:
            return element
        if sid not in self._looked_up:
            self._looked_up[sid] = self._model.getElementBySId(sid)
        return self._looked_up[sid]


class _Expanded(threading.local):
    """The document whose copy without function calls a thread made last and the copy.

    See `_without_function_calls`. A document of libsbml is not safe to share
    between threads, as the kept document of `symbols.read_document` is not,
    so every thread keeps its own copy and never reads the copy of another.
    """

    value: tuple[libsbml.SBMLDocument, libsbml.SBMLDocument] | None = None


#: the document whose copy without function calls this thread made last and
#: the copy, see `_without_function_calls`
_EXPANDED = _Expanded()


def _without_function_calls(doc: libsbml.SBMLDocument) -> libsbml.SBMLDocument | None:
    """Get a copy of a document whose math calls no function definition.

    libsbml derives the unit of a call of a function definition from a
    temporary copy of the body of the function, which it deletes, while it
    keeps the units of the nodes of the formula it derives by their address
    (`UnitFormulaFormatter::unitDefinitionMap`, libsbml 5.21.2): a node
    allocated later at the address of a deleted one gets the unit of that one,
    so the derived unit of a formula with several calls depended on the state
    of the heap of the process, e.g. `mol/l` instead of `mol*s` for a kinetic
    law of the SBML Test Suite case 00856 in some processes. In the copy every
    call is replaced by the body of its function with the arguments
    substituted (`SBMLTransforms.replaceFD`, also for calls within the bodies),
    so libsbml derives the units of nodes which live as long as the copy, the
    units of the math as written with the functions expanded, and computes
    them again for the copy, which a copy of a document whose units libsbml
    computed already carries over. The document itself is not changed, since
    it may be the one `symbols.read_document` shares.

    The copy of the document read last is kept with it per thread
    (`_EXPANDED`), so the reads of a model whose document
    `symbols.read_document` keeps derive its units once, as libsbml derives the units of a document once and keeps them
    with it: a document is not changed between two reads of its units.

    Args:
        doc: the document.

    Returns:
        The copy, `None` for a model without function definitions.
    """
    model: libsbml.Model = doc.getModel()
    if model.getNumFunctionDefinitions() == 0:
        return None
    kept = _EXPANDED.value
    if kept is not None and kept[0] is doc:
        return kept[1]
    copy: libsbml.SBMLDocument = doc.clone()
    copied: libsbml.Model = copy.getModel()
    functions: libsbml.ListOfFunctionDefinitions = copied.getListOfFunctionDefinitions()
    for element in _all_elements(copied):
        if isinstance(element, libsbml.FunctionDefinition):
            continue
        get_math = getattr(element, "getMath", None)
        if get_math is None or not element.isSetMath():
            continue
        math: libsbml.ASTNode = get_math().deepCopy()
        libsbml.SBMLTransforms.replaceFD(math, functions)
        element.setMath(math)
    # the units of the unit definitions in the order of their kinds, as
    # `Units.udef_to_str` leaves them in the model it reads the unit ids of
    # (`model_uid_dict`), so the derived units do not depend on whether the
    # unit ids were read before; libsbml combines the units of a formula in
    # the order of the units of their definitions, e.g. `mitem/s` or `item/ks`
    # for the kinetic law `T_cell_source` of BIOMD0000000875
    for udef in copied.getListOfUnitDefinitions():
        libsbml.UnitDefinition.reorder(udef)
    copied.populateListFormulaUnitsData()
    # the document is held with its copy, so no other document gets its id
    _EXPANDED.value = (doc, copy)
    return copy


def _matching_unit_definition(
    udef: libsbml.UnitDefinition, signatures: list[tuple[str, UnitSignature]]
) -> str | None:
    """Get the id of the first unit definition of the same unit, see `unit_signature`."""
    kinds, factor = unit_signature(udef)
    for uid, (other_kinds, other_factor) in signatures:
        if other_kinds == kinds and _isclose(
            other_factor, factor, rtol=UNIT_FACTOR_RTOL, atol=0.0
        ):
            return uid
    return None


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


def short_unit(unit: str | None) -> str:
    """Get a unit in the short form of pint, e.g. `ng/ml` for `nanogram / milliliter`.

    A result keeps its units in the long form of pint; the labels of plots and
    of probability statements show the short form.

    Args:
        unit: the unit as a result keeps it.

    Returns:
        The short form, empty for no unit and for a dimensionless one, and the
        unit as given if pint does not parse it as a unit, e.g. one with a
        factor or a unit of a model only.
    """
    if not unit:
        return ""
    try:
        parsed = ureg.Unit(unit)
    except PintError, ValueError, TypeError, AttributeError, TokenError:
        return unit
    # the short form of dimensionless is empty
    return f"{parsed:~P}"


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
