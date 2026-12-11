"""The models a request may name and the runner of their panels.

`ModelRegistry` is the models of the service. It is built once at startup from
a mapping of model id to project reference (`ModelRegistry.of`) and is the only
way from a request to a model: `entry` answers an id of that mapping and raises
`UnknownModel` for everything else, so a request can never name a module, a
project reference or a path. A model whose project declares an app
(`sbmlsim.panel.App`) is checked there as well (`_check_app`): a page which
names a panel the model does not declare, a variant the project does not have,
two panels of a page which declare one knob id differently
(`ModelEntry.shared`), a scenario of a page which sets a knob its panels do
not declare or a value which is none of that knob (`_check_scenarios`) and a
scan of a page over such a knob or value (`_check_scans`) are refused at
startup, since the panels of a model are read from its SBML, which a
project is imported without. The declaration of a panel in a variant is the one
of the SBML of that variant (`sbmlsim.project.Project.panels_of`), so the app
is checked in every variant it is served in (`ModelEntry.app_variants`), and
the formulas of the derived targets of every panel of every variant are checked
as well (`_check_derived`), which are math of PEtab the declaration does not
parse.

`PanelRunner` runs a panel of such a model: the values of its knobs become the
pre-initialization of one `Simulation`, the knobs of the grid become a
`Dimension` of the product of their values (`grid_values`: `Knob.values(n)` of
a count, or the values a request gives, e.g. the values of a scan of a page), a derived target
is the value of its formula over the knobs, a value of that dimension when it
reads a knob of the grid and of the pre-initialization otherwise, and the scan
of the two runs on the warm model of the entry. The curves of the `PanelResult`
are the declared curves of the panel, one row per point of the grid in C order
and one row for a request without a grid, in the unit the curve declares or
else in the unit of the model; the x of the result is the grid of `points + 1`
times from 0 to the `end` of the panel, which are in the time unit of the
model, delivered in the `x_unit` the panel declares or else in that time unit,
which `units["x"]` names and which `units(entry, panel)` answers without a run,
so the study data of a panel (`sbmlsim.serve.data`) is drawn on the axis of its
curves. A point which does not integrate is `NaN` and its flat index is in
`failed`, never an exception: a knob value a reader turns to may be a value the
model does not simulate.

A panel declares its units as text, which may be a unit id of its model, e.g.
`mmole_per_l`, so every such text is resolved in the registry of the model
(`DeliveredUnit`, `PanelUnits`, `_resolved`): the runner is the one place which
holds the model and therefore the one place which resolves them, for the x and
the curves of a run and for the study data of the same panel alike, and a
result names a unit the model gives in the short form of pint, as the axes of
the figures of sbmlsim do (`shown_unit`: `h`, `μM`), and a unit a panel
declares by the text of its declaration in that form (`declared_unit`: `mM`
and not the `mmol/l` of a unit id `mM` of the model, `μmol/min/g` in its
order), whether or not its values are converted, which a figure of an
experiment does not keep. Within a panel, and the readouts of a map, one unit
is one text, the one of its first declaration (`panel_curve_units`). The unit of
a curve is the one rule `curve_unit` states, the unit it declares and else the
unit the model gives its selection, so a series of the study data under a curve
is delivered in the unit that curve is drawn in whether the panel declares it
or not. A declared unit is checked against the unit the model gives those
values (`_checked`), the `x_unit` against the time of the model and the unit of
a curve against the unit of its selection, so a declaration which does not
convert is refused once and alike whether a run converts the values or only the
units of the panel are asked for.

A model and its simulator are loaded once per model id and SBML file and kept
warm, and every run of one of them holds its lock: a model keeps the instance
of the engine its simulations run on (`SBMLModel.instance`), which is not
shared between threads at once, and a service runs its sync endpoints in a
thread pool.

A request which waits for the lock of a model, or for its load, holds a thread
of that pool, so the requests of one model could take every thread of the
server and stall the other models and every other sync route. The requests of
one model id which are in the runner at once are therefore bounded
(`MAX_WAITING`, over its variants): one integrates and the others wait, and a
request beyond the bound is refused at once with `ModelBusy`, before it loads
or waits for anything, which a service answers with a 503 to retry. A model
thus holds at most `MAX_WAITING` threads of the server whatever its callers
send, and the threads of the other models and routes stay free.

The panels of a model which share a simulation (`sbmlsim.panel.PanelSimulation`,
the same variant, `end`, `points`, `x_unit`, `preinit` and `derived`) share a
run as well: a page of several panels of one model asks for every panel at the
same state of its knobs at once, and the scan of that state is run once with
the selections of every panel of the variant which shares the simulation
(`_selections`) and kept (`MAX_RUN_BYTES`), so the requests of the other panels at
that state read their curves out of it without integrating. A stored run is
keyed on what decides its numbers (`_run_key`): the warm model, the sha256 of
its SBML, the settings of its simulator, the times and the
resolved scan, i.e. the values of the pre-initialization and of the grid by
their targets, which `_scan` gives the simulator in the canonical order of the
targets, so two panels which declare one state with their knobs in another
order share it, never on the panel. The key is read under the lock of the warm
model, after it was taken, so a request whose state is running waits for that
run and reads it, and every read and write of a stored run is under the lock of
the model which ran it. A run is kept by its last use (`BoundedCache`), and a
panel whose curves a stored run of its state lacks runs it again with the
curves of both, so two groups of panels of one state do not evict each other.

A population panel (`sbmlsim.panel.PopulationPanel`) runs its patients at one
value of its scan (`PanelRunner.population`) on the warm model of its
population SBML (`sbmlsim.serve.population`), kept by the sha256 of its text
(`PanelRunner.population_model`), and its declaration is checked against the
model of every variant its app is served in when the registry is built
(`_check_populations`).

A run is shared since sharing is bitwise on sbmlsim-core: its integrator takes
its steps whatever a scan selects, so a curve does not change with the
selections a scan keeps and an answer read out of a shared run is the answer of
a run of the panel alone, bitwise (measured in #607: the shared curves of two
runs of one state which keep different selections are equal bitwise, on a grid
and on the steps of the integrator, and two runs of one request agree
bitwise). A runner which shares nothing (`max_run_bytes=0`) runs every panel
alone.
"""

from __future__ import annotations

import base64
import logging
import math
import re
import threading
import xml.etree.ElementTree as ElementTree
from collections import Counter
from collections.abc import Callable, Generator, Iterable, Mapping, Sequence, Set
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from functools import lru_cache
from pathlib import Path
from time import perf_counter
from tokenize import TokenError
from typing import TYPE_CHECKING, Any, Final

import numpy as np
from pint.errors import PintError
from pint.facets.plain import PlainUnit

from sbmlsim.distrib import UNCERTAINTY_DIMENSION
from sbmlsim.engine import CORE
from sbmlsim.fit.error_model import FittedNoise, ObservationNoise
from sbmlsim.hashing import canonical_json_sha256, file_sha256
from sbmlsim.log import warn_once
from sbmlsim.model import model_core
from sbmlsim.model.model_sbml import SBMLModel, load_model
from sbmlsim.panel import (
    MAX_INFORMATION_FIGURE_BYTES,
    App,
    AppFigure,
    AppPage,
    ContractError,
    Knob,
    LiveFigure,
    MapPanel,
    PagePart,
    Panel,
    PanelChange,
    PanelCurve,
    PanelData,
    PanelSimulation,
    PanelUncertainty,
    PopulationPanel,
    Scenario,
    dose_times,
    population_payload,
)
from sbmlsim.panel_drawing import check_drawing_knobs, drawing_bindings
from sbmlsim.population.symbols import KNOWN_SYMBOL
from sbmlsim.project import Project, load_project
from sbmlsim.result.scan import STATUS, TIME
from sbmlsim.serve.cache import BoundedCache
from sbmlsim.simulation import Change, Dimension, Scan, Simulation, SteadyState
from sbmlsim.simulator.formula import CompiledFormula, compile_formula, linear_forms
from sbmlsim.units import Quantity, UnitsInformation, short_unit
from sbmlsim.units import ureg as package_ureg

if TYPE_CHECKING:
    from sbmlsim.result import ScanResult
    from sbmlsim.serve.population import PopulationModel, PopulationResult
    from sbmlsim.simulator import Simulator

logger = logging.getLogger(__name__)

__all__ = [
    "MAX_RUN_BYTES",
    "MAX_WAITING",
    "UNITLESS",
    "CurveBand",
    "DeliveredUnit",
    "DrawsError",
    "GridAxis",
    "GridPoints",
    "KnobValueError",
    "ModelBusy",
    "ModelEntry",
    "ModelRegistry",
    "PanelBand",
    "PanelResult",
    "PanelRunner",
    "PanelUnits",
    "PointChange",
    "SeedError",
    "SharedKnob",
    "StepsGridError",
    "UnknownKnob",
    "UnknownModel",
    "UnknownPanel",
    "UnknownVariant",
    "X",
    "check_app_variant",
    "check_draws",
    "check_knobs",
    "check_seed",
    "check_values",
    "check_variant",
    "curve_factor",
    "curve_unit",
    "declared_unit",
    "delivered_times",
    "delivered_unit",
    "grid_values",
    "information_figure_url",
    "knob_conversion",
    "knob_factor",
    "knob_unit",
    "output_rows",
    "output_times",
    "panel_curve_units",
    "point_changes",
    "shown_unit",
    "simulation_rows",
    "time_factor",
    "time_unit",
    "unit_factor",
    "value_unit",
]

#: the key of the time of a result in `PanelResult.units`
X: Final = "x"

#: the points of a knob of the grid of a request: a count of points over the
#: knob as `Knob.values` runs them, or the values themselves, e.g. the values
#: of a scan of a page (`sbmlsim.panel.PageScan`), see `grid_values`
type GridPoints = int | Sequence[float]

#: the bytes of the runs a runner keeps for the panels which share them, 64 MiB,
#: see the module: the panels of a page ask for one state at once, so a run is
#: read within a second of its run and a few runs cover the pages several
#: readers turn at once, while every answer is kept by the cache of the
#: responses (`sbmlsim.serve.cache.MAX_BYTES`) anyway. A run is measured by the
#: bytes of the arrays of its result (`_run_bytes`): every curve of the panels
#: which share its simulation, each at most `MAX_GRID` points of
#: `MAX_POINTS + 1` times of 8 bytes, 1.0 MB, and a panel at most `MAX_CURVES`
#: curves. The four curves of the page of glimepiride of pkdb_models over its
#: largest grid, 64 doses of its 501 times, are 1.03 MB of a run, so the runs
#: keep 65 of them, and a run of one panel at the limits is 16.4 MB, of which
#: they keep 4; the run used least recently is evicted first, and a run larger
#: than the bound is not kept
MAX_RUN_BYTES: Final = 64 * 2**20

#: the requests of one model id which may be in the runner at once, the one
#: which integrates and the ones which wait for its lock or its load, see the
#: module: a page asks for its panels at once, the simulation and the study
#: data of each, so a page of four panels, the largest a model serves (the page
#: of glimepiride of pkdb_models), is eight requests of one model, which wait
#: together for the load of a cold model; every request beyond the bound would
#: hold a thread of the server for a run of seconds and is refused instead. The
#: thread pool of the server (anyio's, 40 threads) thus keeps threads for the
#: other models and routes as long as fewer than 40 / `MAX_WAITING`, five,
#: models are saturated at once
MAX_WAITING: Final = 8

#: the id of the dimension of the grid of a run, which is no SId and so no
#: target, selection or observable of a model: a knob of the id of its target,
#: e.g. `f_renal`, names no dimension, whose id a scan refuses as a target
_GRID_DIMENSION: Final = "panel-grid"

#: the id of the dimension of the patients of a run of a population panel,
#: which is no SId and so no target, selection or observable of a model
_POPULATION_DIMENSION: Final = "panel-patients"

#: the samples of the uncertainties of the models which are kept, one per
#: model, number of draws and seed; a sample is drawn by reading the SBML and
#: is the same for every request of its model, see `_sample`
_SAMPLES: Final = 8

#: the errors the parsing of a unit raises: the ones of pint, whose
#: `UndefinedUnitError` is an `AttributeError`, and the ones of its parser, see
#: `sbmlsim.units.short_unit`
_UNIT_ERRORS: Final = (PintError, TokenError, ValueError, TypeError, AttributeError)


class UnknownModel(LookupError):
    """A model id which the registry does not serve."""


class UnknownPanel(LookupError):
    """A panel id which a served model does not declare."""


class UnknownKnob(ValueError):
    """A knob id which the panel of a run does not declare.

    It is the one error of a run which a request is answered with, so a
    service answers it and no other `ValueError` of the simulation, which
    would carry what the service is made of into a response.
    """


class KnobValueError(UnknownKnob):
    """A value of a knob, or the points of a grid over it, which its declaration does not take.

    A request is answered with it as with `UnknownKnob`, a 422 whose message
    names the knob, the value and what the knob takes, and nothing of the
    service: a value outside the bounds of a range knob, a value which is none
    of the choices of a choice knob, or a grid over a choice knob of other
    points than its choices.
    """


class StepsGridError(UnknownKnob):
    """A grid of a panel whose simulation outputs the steps of the integrator.

    The steps of the integrator are times of their own for every point of a
    grid, which share no x a result delivers its rows on, so such a panel runs
    one point, see `check_knobs`; a request of a grid is answered with a 422,
    as `UnknownKnob` is.
    """


class DrawsError(ValueError):
    """More draws of its uncertainty than the panel of a run declares.

    Like `UnknownKnob` it is an error of a request, with a message which names
    the panel and the draws of its sample and nothing of the service: a 422.
    More draws than the sample holds are refused rather than cut, as a value
    outside the bounds of a knob is refused, so a page never states a band it
    did not get.
    """


class SeedError(ValueError):
    """A panel of a model with draws of distrib which declares no seed.

    The model draws a value of distrib in an initial assignment, which every
    simulation draws from its seed, and the panel declares none
    (`sbmlsim.panel.PanelSimulation.seed`), so it has no run. sbmlsim never
    chooses a seed. A service answers it with a 422 whose message names the
    panel, the draws and the seed to declare, see `check_seed`.
    """


class ModelBusy(RuntimeError):
    """A request of a model which has as many requests in the runner as it may.

    It is refused before it loads or waits for anything, see the module and
    `MAX_WAITING`; a service answers it with a 503 to retry, whose message
    names nothing of the service.
    """


class UnknownVariant(ValueError):
    """A variant which the project of a model does not have.

    Like `UnknownKnob` it is an error of a request, with a message which names
    the model and its variants and nothing of the service.
    """


def check_variant(entry: ModelEntry, variant: str | None) -> None:
    """Check the variant of a request against the variants of a project.

    Args:
        entry: the entry of the model of the request.
        variant: the variant the request names, `None` for the one the panel
            declares, which needs no check.

    Raises:
        UnknownVariant: naming the model and its variants, for a variant the
            project does not have.
    """
    if variant is not None and variant not in entry.project.variants:
        raise UnknownVariant(
            f"The model '{entry.id}' has no variant '{variant}'; "
            f"its variants are {sorted(entry.project.variants)}."
        )


def check_app_variant(entry: ModelEntry, variant: str | None) -> None:
    """Check the variant of a request of the app of a model.

    The app is served in the variants of `ModelEntry.app_variants`, the ones
    its pages were checked in when the registry was built, and in no other.

    Args:
        entry: the entry of the model of the request.
        variant: the variant the request names, `None` for the default one.

    Raises:
        UnknownVariant: naming the model and its variants, for a variant the
            project does not have, and naming the model and the variants of
            its app, for a variant the app does not name.
    """
    check_variant(entry, variant)
    offered = entry.app_variants()
    if variant is not None and variant not in offered:
        raise UnknownVariant(
            f"The app of the model '{entry.id}' offers no variant '{variant}'; "
            f"its variants are {sorted(str(name) for name in offered)}."
        )


def check_knobs(
    panel: Panel, values: Mapping[str, float], grid: Mapping[str, GridPoints]
) -> None:
    """Check the ids of a request against the knobs a panel declares.

    It is the one check of a request which needs the panel and no model, so a
    request which names something else costs nothing: a run does it before it
    loads a model and a service does it before it answers from its cache,
    which must not turn an id the panel does not declare into an answer.

    Args:
        panel: the panel of the request.
        values: the value of a knob by its id.
        grid: the points of a knob of the grid by its id.

    Raises:
        UnknownKnob: naming the ids, if `values` or `grid` name something
            which is no knob of the panel.
        StepsGridError: naming the panel, for a grid of a panel whose
            simulation outputs the steps of the integrator, whose points have
            times of their own and share no x.
    """
    knobs = sorted(knob.id for knob in panel.knobs)
    unknown = sorted((set(values) | set(grid)).difference(knobs))
    if unknown:
        raise UnknownKnob(
            f"{unknown} are no knobs of the panel '{panel.id}', which has {knobs}."
        )
    if grid and panel.simulation.output == "steps":
        raise StepsGridError(
            f"The panel '{panel.id}' outputs the steps of the integrator, whose "
            f"times differ by the point, so it runs one point and no grid over "
            f"{sorted(grid)}."
        )


def check_draws(panel: Panel, draws: int) -> int:
    """Get the draws of a request, against the uncertainty a panel declares.

    It is a check of a request and needs no model, as `check_knobs` is: a
    request for draws a panel does not have is refused before anything is
    loaded and never answered from a cache.

    Args:
        panel: the panel of the request.
        draws: the draws the request asks for, `0` for none.

    Returns:
        The draws to run: the ones which were asked for, and `0` for a request
        which asked for none and for a panel which declares no uncertainty,
        whatever it asked for, so a panel of the curves alone answers the
        curves alone.

    Raises:
        DrawsError: naming the panel, for more draws than its sample holds.
    """
    declared = panel.simulation.uncertainty
    if declared is None or draws <= 0:
        return 0
    if draws > declared.max_draws:
        raise DrawsError(
            f"The panel '{panel.id}' carries {declared.max_draws} draws of its "
            f"uncertainty, {draws} were asked for."
        )
    return draws


def check_values(
    panel: Panel, values: Mapping[str, float], grid: Mapping[str, GridPoints]
) -> None:
    """Check the values of a request against the knobs a panel declares.

    A value is a value its knob takes: within the bounds of a range knob,
    whether it is a named stop of it or not, or one of the choices of a choice
    knob; and a grid of a count of points over a choice knob runs its choices,
    so it has as many points as the knob has choices. A grid of values, the
    values of a scan of a page (`sbmlsim.panel.PageScan`), is of values the
    knob takes, each once. A request of another value runs a model in a state
    the panel does not declare, e.g. a renal function a build of the model has
    no class of, and is refused before it runs or is answered from the cache.
    The ids are checked first (`check_knobs`), so every id here is a knob of
    the panel; it is a check of a request and not of a run, which
    `PanelRunner.run` runs as it is given.

    Args:
        panel: the panel of the request, the declaration of the variant the
            request names.
        values: the value of a knob by its id.
        grid: the points of a knob of the grid by its id.

    Raises:
        KnobValueError: naming the knob, the value and what the knob takes,
            for the first value of `values` or `grid` its knob does not take,
            and for a value a grid of values gives twice.
    """
    knobs = {knob.id: knob for knob in panel.knobs}
    for knob_id, value in values.items():
        knob = knobs.get(knob_id)
        if knob is None:
            continue
        taken = _no_value_of(knob, value)
        if taken:
            raise KnobValueError(
                f"The value {value!r} of the knob '{knob_id}' of the panel "
                f"'{panel.id}' is {taken}."
            )
    for knob_id, points in grid.items():
        knob = knobs.get(knob_id)
        if knob is None:
            continue
        if not isinstance(points, int):
            for value in points:
                taken = _no_value_of(knob, value)
                if taken:
                    raise KnobValueError(
                        f"The value {value!r} of the grid over the knob '{knob_id}' "
                        f"of the panel '{panel.id}' is {taken}."
                    )
            twice = sorted(value for value, n in Counter(points).items() if n > 1)
            if twice:
                raise KnobValueError(
                    f"The grid over the knob '{knob_id}' of the panel '{panel.id}' "
                    f"gives the values {twice} twice; a grid runs a value once."
                )
            continue
        if knob.kind != "choice" or points == len(knob.choices):
            continue
        raise KnobValueError(
            f"A grid of {points} points over the knob '{knob_id}' of the panel "
            f"'{panel.id}' is none it runs: a grid over it runs its "
            f"{len(knob.choices)} choices."
        )


def grid_values(knob: Knob, points: GridPoints) -> tuple[float, ...]:
    """Get the values of a knob a grid of a request runs.

    Args:
        knob: the knob of the grid.
        points: the points of the grid over it: a count, whose values are
            `Knob.values` of it, or the values themselves.

    Returns:
        The values, in the order they are run.

    Raises:
        ValueError: for a count of fewer than one point, see `Knob.values`.
    """
    if isinstance(points, int):
        return knob.values(points)
    return tuple(float(value) for value in points)


@dataclass(frozen=True)
class SharedKnob:
    """A knob the shell of a page of an app owns, see `ModelEntry.shared`.

    It is a knob more than one panel of the page declares or one a scenario
    of the page sets. A shell shows one control of it for the page and sets
    every panel of `panels` from that control, so the plots of the page are of
    one state.

    Attributes:
        knob: its declaration, which every panel of `panels` declares alike.
        panels: the panels, map panels and live figures of the page which
            declare it, in the order the page shows them.
    """

    knob: Knob
    panels: tuple[PagePart, ...]


@dataclass(frozen=True)
class ModelEntry:
    """A model of the registry, see `ModelRegistry`.

    The panels of a model may differ by its variant: the declaration of a
    panel in a variant is the one of the SBML of that variant
    (`sbmlsim.project.Project.panels_of`), so the pages of the app and the
    knobs they share are worked out per variant (`pages`, `shared`), once for
    each and kept.

    Attributes:
        id: the id of the model, the one a request names.
        project: the project of the model package.
        title: the title of the model, as it is shown.
    """

    id: str
    project: Project
    title: str
    #: the panels of each page of the app, by the name of the variant
    _pages: dict[str | None, dict[str, tuple[PagePart, ...]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: the live figures which were derived, by the variant and their id
    _live: dict[str | None, dict[str, LiveFigure]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: the lock of the derivation of the live figures
    _live_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False, compare=False
    )
    #: the knobs the shell of each page owns, by the name of the variant
    _shared: dict[str | None, dict[str, tuple[SharedKnob, ...]]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: the data URL of the information figure of the app, by its path
    _information: dict[str, str] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    #: the fitted noise of the observables of the adopted fits, read once
    _noise: list[FittedNoise] = field(
        default_factory=list, init=False, repr=False, compare=False
    )

    def noise(self) -> FittedNoise:
        """Get the fitted noise of the observables of the adopted fits of the project.

        The records are read once, see `sbmlsim.project.Project.fitted_noise`;
        the prediction bands of the panels of the model, see `panel_noise`.
        Records which cannot be read (e.g. of an older version, which
        `sbmlsim.fit.records.migrate` rewrites) give no noise, with one
        warning: the panels draw the bands of their draws alone, as the
        draws come from the SBML and not from the records.
        """
        if not self._noise:
            try:
                noise = self.project.fitted_noise()
            except (ValueError, FileNotFoundError, KeyError) as err:
                logger.warning(
                    "The model '%s' has no prediction bands: the records of its "
                    "adopted fits cannot be read: %s",
                    self.id,
                    err,
                )
                noise = FittedNoise()
            self._noise.append(noise)
        return self._noise[0]

    def information_figure(self) -> str | None:
        """Get the information figure of the app of the model as a data URL.

        The file is read once (`information_figure_url`), which the
        registry of a service does at startup (`_check_app`).

        Returns:
            The data URL of the SVG, `None` for a model without an app or an
            app without an information figure.

        Raises:
            ValueError: see `information_figure_url`.
        """
        app = self.project.load_app()
        if app is None or app.information_figure is None:
            return None
        path = app.information_figure
        url = self._information.get(path)
        if url is None:
            url = self._information[path] = information_figure_url(
                self.project.root, path, f"the app of the model '{self.id}'"
            )
        return url

    def variant_name(self, variant: str | None) -> str | None:
        """Get the name of a variant of the model, the default one for `None`.

        Args:
            variant: the name of a variant, `None` for the default variant.

        Returns:
            The name, the first variant of the project for `None`, which is
            its default; `None` for a project without variants, whose panels
            cannot be read (`sbmlsim.project.Project.panels_of`).
        """
        if variant is not None or not self.project.variants:
            return variant
        return next(iter(self.project.variants))

    def app_variants(self) -> tuple[str | None, ...]:
        """Get the variants the app of the model is served in.

        They are the default variant of the project, which a request without
        a variant is answered with, and the variants the app names
        (`sbmlsim.panel.App.variants`), which a reader switches between: the
        pages of the app are checked in each of them when the registry of a
        service is built (`_check_app`), and the app is served in no other.

        Returns:
            The names, the default variant first and the others in the order
            the app names them; the default variant alone for a model without
            an app.
        """
        default = self.variant_name(None)
        app = self.project.load_app()
        named = [] if app is None else [variant.id for variant in app.variants]
        return (default, *(name for name in named if name != default))

    def parts(self, variant: str | None = None) -> dict[str, PagePart]:
        """Get what a page of the app may name in a variant of the model.

        Args:
            variant: the name of the variant, the default variant without.

        Returns:
            The panels, the map panels, the live figures and the population
            panels the variant declares (`sbmlsim.project.Project.panels_of`,
            `maps_of`, `live_figures_of`, `populations_of`), by their id, in
            that order.
        """
        return {
            **self.project.panels_of(variant),
            **self.project.maps_of(variant),
            **self.project.live_figures_of(variant),
            **self.project.populations_of(variant),
        }

    def lives(self, variant: str | None = None) -> dict[str, LiveFigure]:
        """Get the live figures of a variant of the model, derived once and kept.

        Every live figure the variant declares is derived from a run of its
        experiment (`sbmlsim.live.derive_live_figures`, every experiment run
        once), which is seconds and not a request: a service derives them when
        its registry is built (`ModelRegistry.of`, `_check_live`), so a figure
        which cannot be derived refuses the startup, and a request reads them.
        A registry built otherwise derives them on the first use, under a
        lock, which a route takes inside the admission of its model.

        Args:
            variant: the name of the variant, the default variant without.

        Returns:
            The live figures by their id.

        Raises:
            sbmlsim.panel.ContractError: naming the live figure, for a figure
                which cannot be derived.
        """
        from sbmlsim.live import derive_live_figures

        name = self.variant_name(variant)
        with self._live_lock:
            figures = self._live.get(name)
            if figures is None:
                declared = self.project.live_figures_of(name)
                figures = self._live[name] = derive_live_figures(
                    self.project, list(declared.values()), name
                )
        return figures

    def columns(self, variant: str | None = None) -> dict[str, int]:
        """Get the columns of plots of every live figure of a variant.

        They are the columns of the spec of the derived figure
        (`sbmlsim.panel.LiveFigure.columns`), which the head of the figure in
        the app carries (`sbmlsim.serve.payload.PanelSummary.columns`). A
        variant which declares no live figure derives nothing.

        Args:
            variant: the name of the variant, the default variant without.

        Returns:
            The columns by the id of the live figure.

        Raises:
            sbmlsim.panel.ContractError: naming the live figure, for a figure
                which cannot be derived.
        """
        if not self.project.live_figures_of(variant):
            return {}
        return {key: figure.columns for key, figure in self.lives(variant).items()}

    def live(self, figure_id: str, variant: str | None = None) -> LiveFigure:
        """Get a live figure of the model, see `lives`.

        Raises:
            UnknownPanel: naming the id, for a live figure the variant does
                not declare.
            sbmlsim.panel.ContractError: for a figure which cannot be derived.
        """
        if figure_id not in self.project.live_figures_of(variant):
            within = "" if variant is None else f" in its variant '{variant}'"
            raise UnknownPanel(
                f"'{figure_id}' is no live figure of the model '{self.id}'{within}."
            )
        return self.lives(variant)[figure_id]

    def pages(self, variant: str | None = None) -> dict[str, tuple[PagePart, ...]]:
        """Get the panels of each page of the app of the model in a variant.

        They are the panels `ModelRegistry.panel` serves for that variant,
        read once, so the knobs a page shares (`shared`) and the heads of its
        panels which the app carries (`sbmlsim.serve.payload.AppResponse`) are
        of one reading of the SBML of the variant.

        Args:
            variant: the name of the variant, the default variant without.

        Returns:
            The panels, map panels and live figures of every page by its id,
            in the order the page shows them; a model without an app has no
            pages.

        Raises:
            KeyError: for a page which names a panel the variant does not
                declare, which `_check_app` refuses first for the variants of
                `app_variants`, and for a variant the project does not have.
        """
        name = self.variant_name(variant)
        if name not in self._pages:
            app = self.project.load_app()
            if app is None:
                return {}
            panels = self.parts(name)
            self._pages[name] = {
                page.id: tuple(panels[one] for one in page.panels) for page in app.pages
            }
        return self._pages[name]

    def shared(self, variant: str | None = None) -> dict[str, tuple[SharedKnob, ...]]:
        """Get the knobs the shell of each page of the app of the model owns.

        They are derived from the panels and are no part of the declaration of
        the app (`sbmlsim.panel.App`): the app names the panels of a page, the
        panels declare their knobs, and a knob id which more than one panel of
        a page declares is one knob of that page. A knob a scenario of the
        page sets (`sbmlsim.panel.Scenario`), a knob a reader may scan on the
        page (`sbmlsim.panel.PageScan`), or a region of the figure of a
        page which shows it opens or prints (`sbmlsim.panel.AppFigure.knobs`),
        is a knob of the page as well,
        even when one panel declares it: the shell sets it when a reader picks
        the scenario, so it owns its control, and a panel shows no control of
        a knob the shell sets. They are worked out once per variant, from the
        panels `ModelRegistry.panel` serves for it, which a service does when
        its registry is built (`ModelRegistry.of`), so a page whose panels
        declare one id differently is refused at startup.

        Args:
            variant: the name of the variant, the default variant without.

        Returns:
            The shared knobs of every page by its id, each in the order the
            first panel which declares one lists them (`_shared_knobs`); a page
            whose panels share none and which has no scenario has none, and a
            model without an app has no pages.

        Raises:
            ValueError: naming the model, the variant, the page, the knob id,
                the two panels and the fields, for a page two of whose panels
                declare one knob id differently, see `_shared_knobs`.
            KeyError: for a page which names a panel the variant does not
                declare, which `_check_app` refuses first.
        """
        name = self.variant_name(variant)
        if name not in self._shared:
            app = self.project.load_app()
            if app is None:
                return {}
            pages = self.pages(name)
            # the scenarios of this variant, which may be its own (#524)
            scenarios = app.scenarios_of(name)
            # the knobs the regions of the figure open, which the shell of a
            # page of the figure sets, as it sets the knobs of a scenario
            regions = set() if app.figure is None else app.figure.region_knobs()
            self._shared[name] = {
                page.id: _shared_knobs(
                    f"the model '{self.id}' in its variant '{name}'",
                    page.id,
                    list(pages[page.id]),
                    {
                        knob
                        for scenario in scenarios[page.id]
                        for knob in scenario.values
                    }
                    | {scan.knob for scan in page.scan}
                    | (regions if page.figure else set()),
                )
                for page in app.pages
            }
        return self._shared[name]


class ModelRegistry:
    """The models a request may name, see the module."""

    def __init__(self, entries: Mapping[str, ModelEntry]) -> None:
        """Create a registry of entries, see `of` for the one of a service.

        Args:
            entries: the entry of every model id, in the order they are
                served.
        """
        self._entries: dict[str, ModelEntry] = dict(entries)

    def __repr__(self) -> str:
        """Get the representation."""
        return f"ModelRegistry({list(self._entries)})"

    @classmethod
    def of(cls, specs: Mapping[str, str]) -> ModelRegistry:
        """Create the registry of the projects of their references.

        Every project is loaded once, here, so that a request reaches a model
        of the mapping and nothing else.

        Args:
            specs: the project reference `module:attribute` of every model id.

        Returns:
            The registry.

        Raises:
            ValueError: for a reference which is no project, see
                `sbmlsim.project.load_project`; naming the model, the page and
                the panels, for an app whose page names a panel the model does
                not declare, naming the model and the variants, for an app
                which names a variant the project does not have, and naming
                the model, the page, the knob id and the two panels, for a page
                whose panels declare one knob id differently, and naming the
                model, the page, the scenario, the knob and the panel, for a
                scenario of a value no panel of its page takes, see
                `_check_app`; naming the model, the variant, the panel and
                the target or the knob, for a formula of a derived target
                which is no math or reads no knob of its panel and for a knob
                without a target which no formula reads, see `_check_derived`;
                naming the population panel, the model, the variant and the
                reason, for a population panel the model cannot run, see
                `_check_populations`.
            ImportError: if the module of a reference is not imported.
        """
        return cls.of_projects(
            {model_id: load_project(reference) for model_id, reference in specs.items()}
        )

    @classmethod
    def of_projects(cls, projects: Mapping[str, Project]) -> ModelRegistry:
        """Create the registry of projects, with the checks of `of`.

        Args:
            projects: the project of every model id.

        Returns:
            The registry.

        Raises:
            ValueError: for an app or a panel `of` refuses.
        """
        entries: dict[str, ModelEntry] = {}
        for model_id, project in projects.items():
            entry = ModelEntry(
                id=model_id,
                project=project,
                title=project.title or project.name,
            )
            _check_app(entry)
            _check_derived(entry)
            _check_populations(entry)
            _check_live(entry)
            entries[model_id] = entry
            logger.info("The model '%s' is the project '%s'.", model_id, project.name)
        return cls(entries)

    def ids(self) -> tuple[str, ...]:
        """Get the ids of the served models, in the order they are served."""
        return tuple(self._entries)

    def entry(self, model_id: str) -> ModelEntry:
        """Get the entry of a model id.

        Args:
            model_id: the id a request names.

        Returns:
            The entry.

        Raises:
            UnknownModel: naming the id, for an id which is not served.
        """
        try:
            return self._entries[model_id]
        except KeyError:
            raise UnknownModel(f"'{model_id}' is no model of this service.") from None

    def map(self, model_id: str, map_id: str, variant: str | None = None) -> MapPanel:
        """Get a map panel of a served model in a variant.

        Args:
            model_id: the id of the model.
            map_id: the id of the map panel.
            variant: the name of the variant, the default variant without.

        Returns:
            The map panel of the annotation of the SBML of the variant.

        Raises:
            UnknownModel: for a model which is not served.
            UnknownVariant: for a variant the project does not have.
            UnknownPanel: naming the id, for a map panel the variant does not
                declare.
        """
        entry = self.entry(model_id)
        check_variant(entry, variant)
        maps = entry.project.maps_of(variant)
        try:
            return maps[map_id]
        except KeyError:
            within = "" if variant is None else f" in its variant '{variant}'"
            raise UnknownPanel(
                f"'{map_id}' is no map panel of the model '{model_id}'{within}."
            ) from None

    def live(
        self, model_id: str, figure_id: str, variant: str | None = None
    ) -> LiveFigure:
        """Get a live figure of a served model in a variant, see `ModelEntry.live`.

        Raises:
            UnknownModel: for a model which is not served.
            UnknownVariant: for a variant the project does not have.
            UnknownPanel: naming the id, for a live figure the variant does
                not declare.
            sbmlsim.panel.ContractError: for a figure which cannot be derived.
        """
        entry = self.entry(model_id)
        check_variant(entry, variant)
        return entry.live(figure_id, variant)

    def panel(self, model_id: str, panel_id: str, variant: str | None = None) -> Panel:
        """Get a panel of a served model in a variant.

        The panels are the ones of the variant, the annotated ones of its SBML
        with the declarations of the project over them
        (`sbmlsim.project.Project.panels_of`), which reads the SBML once and
        keeps them: the declaration of a panel in a variant is the one of that
        variant.

        Args:
            model_id: the id of the model.
            panel_id: the id of the panel.
            variant: the name of the variant, the default variant without.

        Returns:
            The panel.

        Raises:
            UnknownModel: for a model which is not served.
            UnknownVariant: for a variant the project does not have.
            UnknownPanel: naming the id, for a panel the variant does not
                declare.
        """
        entry = self.entry(model_id)
        check_variant(entry, variant)
        panels = entry.project.panels_of(variant)
        try:
            return panels[panel_id]
        except KeyError:
            within = "" if variant is None else f" in its variant '{variant}'"
            raise UnknownPanel(
                f"'{panel_id}' is no panel of the model '{model_id}'{within}."
            ) from None

    def population(
        self, model_id: str, population_id: str, variant: str | None = None
    ) -> PopulationPanel:
        """Get a population panel of a served model in a variant.

        Args:
            model_id: the id of the model.
            population_id: the id of the population panel.
            variant: the name of the variant, the default variant without.

        Returns:
            The population panel of the variant
            (`sbmlsim.project.Project.populations_of`).

        Raises:
            UnknownModel: for a model which is not served.
            UnknownVariant: for a variant the project does not have.
            UnknownPanel: naming the id, for a population panel the variant
                does not declare.
        """
        entry = self.entry(model_id)
        check_variant(entry, variant)
        populations = entry.project.populations_of(variant)
        try:
            return populations[population_id]
        except KeyError:
            within = "" if variant is None else f" in its variant '{variant}'"
            raise UnknownPanel(
                f"'{population_id}' is no population panel of the model "
                f"'{model_id}'{within}."
            ) from None


#: the namespace of SVG
SVG_NS: Final = "http://www.w3.org/2000/svg"


def information_figure_url(root: Path, path: str, of: str) -> str:
    """Read the information figure of an app into a data URL of its SVG.

    Args:
        root: the root of the project, which the path is relative to.
        path: the path of the SVG file, see `sbmlsim.panel.App.information_figure`.
        of: what declares it, e.g. `the app of the model 'hctz'`, for a problem.

    Returns:
        `data:image/svg+xml;base64,` and the bytes of the file.

    Raises:
        ValueError: naming the path and the model, for a file which leaves the
            root of the project (a link), which is no file, which is larger
            than `MAX_INFORMATION_FIGURE_BYTES` and which is no SVG, an XML
            document whose root is no `svg` of the namespace of SVG, and
            naming the element, for a drawing which binds an element to a knob
            (`sbmlsim.panel_drawing`), which an image does not follow.
    """
    what = f"The information figure '{path}' of {of}"
    file = (root / path).resolve()
    if not file.is_relative_to(root.resolve()):
        raise ValueError(f"{what} leaves the root of the project '{root}'.")
    if not file.is_file():
        raise ValueError(
            f"{what} is no file below the root of the project '{root}'; the "
            f"factory of the model writes it, so run the factory first."
        )
    data = file.read_bytes()
    if len(data) > MAX_INFORMATION_FIGURE_BYTES:
        raise ValueError(
            f"{what} is {len(data)} bytes; an app carries at most "
            f"{MAX_INFORMATION_FIGURE_BYTES} bytes of it, so draw a simpler figure."
        )
    try:
        tag = ElementTree.fromstring(data).tag
    except ElementTree.ParseError as err:
        raise ValueError(f"{what} is no SVG: {err}") from err
    if tag != f"{{{SVG_NS}}}svg":
        raise ValueError(
            f"{what} is no SVG: its root is '{tag}' and not an 'svg' of the "
            f"namespace '{SVG_NS}'."
        )
    try:
        bindings = drawing_bindings(data.decode("utf-8"))
    except (UnicodeDecodeError, ValueError) as err:
        raise ValueError(f"{what}: {err}") from err
    if bindings:
        raise ValueError(
            f"{what} binds the element '{bindings[0].element}' to the knob "
            f"'{bindings[0].knob}'; the information figure is an image, which "
            "follows no knob, so a drawing which follows the knobs is the figure "
            "of a page (`App.figure`)."
        )
    return "data:image/svg+xml;base64," + base64.b64encode(data).decode("ascii")


def _check_app(entry: ModelEntry) -> None:
    """Check the app of a model against the panels and variants of its project.

    A page of an app is a list of panel ids and a variant of an app is a
    variant of the model (`sbmlsim.panel.App`), neither of which the
    declaration can check itself: the panels of a model are read from its SBML
    and a project is imported without it. It is checked here, where the models
    of a service are registered, so an app which names something the model does
    not declare is a problem of the startup of the service, before any request,
    and never one of a request.

    The panels of a model may differ by its variant, so the app is checked in
    every variant it is served in (`ModelEntry.app_variants`): the default
    variant and the variants the app names. In each, every panel of every page
    is a panel of the variant, the panels of a page declare a knob id alike
    (`ModelEntry.shared`) and the scenarios of a page set knobs of its panels
    to values of them (`_check_scenarios`). The variants are checked first, so
    an app of an unknown variant is refused without reading an SBML.

    A model which declares no app is not checked here and reads nothing. An app
    with a figure also loads the compiled model of each variant it is served
    in, to check the curves the figure selects (`_check_figure`); that load is
    not the warm model of a runner, which a registry has not yet, so such a
    model is loaded once more when it is first run.

    Args:
        entry: the model of the registry.

    Raises:
        ValueError: naming the model and the variants, for an app which names
            a variant the project does not have; naming the model, the
            variant, the page and the panels, for a page which names a panel
            the variant does not declare; naming the model, the variant, the
            page, the knob id and the two panels, for a page whose panels
            declare one knob id differently, see `ModelEntry.shared`; naming
            the model, the variant, the page, the scenario, the knob and the
            panel, for a scenario which sets a knob no panel of its page
            declares or a value which is no value of that knob, see
            `_check_scenarios`; naming the model, the variant, the key path,
            the panel and the curve, for a curve of a panel the figure selects
            which the compiled model cannot select, see `_check_figure`; if
            the project has no model variants, see
            `sbmlsim.project.Project.panels_of`.
        FileNotFoundError: if the SBML the panels are read from is no file,
            which is a problem of the service and not of a request.
    """
    app = entry.project.load_app()
    if app is None:
        return
    entry.information_figure()
    variants = sorted(entry.project.variants)
    unknown = sorted({variant.id for variant in app.variants}.difference(variants))
    if unknown:
        raise ValueError(
            f"The app of the model '{entry.id}' names the variants {unknown}, "
            f"which its project does not have; its variants are {variants}."
        )
    for variant in entry.app_variants():
        model = f"the model '{entry.id}' in its variant '{variant}'"
        declared = sorted(entry.parts(variant))
        for page in app.pages:
            missing = sorted(set(page.panels).difference(declared))
            if missing:
                raise ValueError(
                    f"The page '{page.id}' of the app of {model} shows the panels "
                    f"{missing}, which the variant does not declare; its panels "
                    f"are {declared}."
                )
        # the shared knobs of every page, which raise for one id declared
        # twice, so the knobs a scenario sets are of one declaration per page
        _ = entry.shared(variant)
        pages = entry.pages(variant)
        # the scenarios of this variant, the page's own where it declares none
        scenarios = app.scenarios_of(variant)
        for page in app.pages:
            _check_scenarios(model, page, scenarios[page.id], pages[page.id])
            _check_scans(model, page, pages[page.id])
        if app.figure is not None:
            _check_figure_population(model, app, pages)
            try:
                app.check_figure_knobs(
                    {
                        page_id: {
                            knob.id
                            for part in parts
                            if not isinstance(part, PopulationPanel)
                            for knob in part.knobs
                        }
                        for page_id, parts in pages.items()
                    }
                )
            except ValueError as err:
                raise ValueError(f"The app of {model}: {err}") from err
            _check_figure(entry, variant, model, app.figure, pages)
            _check_drawing(model, app, entry.shared(variant))


def _check_figure(
    entry: ModelEntry,
    variant: str | None,
    where: str,
    figure: AppFigure,
    pages: Mapping[str, Sequence[PagePart]],
) -> None:
    """Check the curves of the panels a figure selects against the compiled model.

    The ids of the readouts of a figure are the ones of the id scheme of
    pkpdsim, which never compiles a model, so a panel may name an id the model
    does not have and would be drawn blank. `sbmlsim.panel_figure.restrict_to_model`
    is what an author applies to avoid it; this is the backstop for a figure
    which declares such a curve anyway. The model is loaded only for an app
    with a figure.

    Args:
        entry: the model of the registry.
        variant: the variant the app is served in.
        where: `the model ... in its variant ...`, for the message.
        figure: the figure of the app.
        pages: the panels of every page in the variant.

    Raises:
        ValueError: naming the model, the variant, the key path, the panel and
            the curve, for a curve the compiled model cannot select; naming the
            curve for a unit it does not convert to, see `curve_unit`.
    """
    selected = {
        part.id: part
        for parts in pages.values()
        for part in parts
        if isinstance(part, Panel)
    }
    keys = {
        pid: key for key, ids in figure.panels.items() for pid in ids if pid in selected
    }
    if not keys:
        return
    path = entry.project.variant_path(variant).resolve()
    model = _load(entry, (entry.id, path), path, "").model
    for pid, key in keys.items():
        for curve in selected[pid].curves:
            if not model.has_selection(curve.id):
                raise ValueError(
                    f"The figure of the app of {where} selects the panel "
                    f"'{pid}' at '{key}', whose curve '{curve.id}' the model "
                    "does not have; the ids of a figure are checked with "
                    "`sbmlsim.panel_figure.restrict_to_model`."
                )
            curve_unit(model, curve)


def _check_scenarios(
    model: str,
    page: AppPage,
    scenarios: Sequence[Scenario],
    panels: Sequence[PagePart],
) -> None:
    """Check the scenarios of a page of an app against the knobs of its panels.

    A scenario (`sbmlsim.panel.Scenario`) sets knobs of its page, which the
    declaration cannot check, since the panels are read from the SBML: a key
    which no panel of the page declares sets nothing a reader sees, and a
    value which is no value of its knob in a panel which declares it, outside
    the bounds of a range knob or none of the choices of a choice knob, is a
    state that panel cannot be in.

    Args:
        model: the model and the variant of the panels, which a problem
            names, e.g. `the model 'hctz' in its variant 'default'`.
        page: the page of the app, which a problem names.
        scenarios: the scenarios of the page in this variant, which are its
            own or the ones the variant declares, see
            `sbmlsim.panel.App.scenarios_of` (#524).
        panels: the panels of the page, in the order it shows them.

    Raises:
        ValueError: naming the model, the variant, the page, the scenario and
            the knob, for a knob no panel of the page declares, and naming the
            panel as well, for a value which is no value of the knob in that
            panel.
    """
    for scenario in scenarios:
        for knob_id, value in scenario.values.items():
            where = (
                f"The scenario '{scenario.id}' of the page '{page.id}' of the app "
                f"of {model}"
            )
            declaring = [
                (panel, knob)
                for panel in panels
                if not isinstance(panel, PopulationPanel)
                for knob in panel.knobs
                if knob.id == knob_id
            ]
            if not declaring:
                _refuse_population_knob(f"{where} sets", knob_id, panels)
                raise ValueError(
                    f"{where} sets the knob '{knob_id}', which no panel of the page "
                    f"declares; the panels are {[panel.id for panel in panels]}."
                )
            for panel, knob in declaring:
                problem = _no_value_of(knob, value)
                if problem:
                    raise ValueError(
                        f"{where} sets the knob '{knob_id}' to {value}, which is "
                        f"{problem} of the knob in the panel '{panel.id}'."
                    )


def _check_scans(model: str, page: AppPage, panels: Sequence[PagePart]) -> None:
    """Check the scans of a page of an app against the knobs of its parts.

    A scan (`sbmlsim.panel.PageScan`) runs its knob over its values in every
    part of the page which declares it, which the declaration cannot check,
    since the parts are read from the SBML: a knob which no part declares
    scans nothing a reader sees, a value which is no value of its knob in a
    part which declares it is a state that part cannot be in, and a panel of
    the steps of the integrator, whose points have times of their own, runs
    no grid (`check_knobs`), which a scan of it is. The values a scan resolves
    to from its knob (`PageScan.resolved`) are checked, so a scan of the
    stops of a knob without two of them is refused here as well.

    Args:
        model: the model and the variant of the parts, which a problem names,
            e.g. `the model 'hctz' in its variant 'default'`.
        page: the page of the app, which a problem names.
        panels: the parts of the page, in the order it shows them.

    Raises:
        ValueError: naming the model, the variant, the page and the knob, for
            a knob no part of the page declares and for values the knob does
            not resolve, and naming the part as well, for a value which is no
            value of the knob in that part and for a panel of the steps of the
            integrator.
    """
    for scan in page.scan:
        where = (
            f"The scan of the knob '{scan.knob}' of the page '{page.id}' of the "
            f"app of {model}"
        )
        declaring = [
            (panel, knob)
            for panel in panels
            if not isinstance(panel, PopulationPanel)
            for knob in panel.knobs
            if knob.id == scan.knob
        ]
        if not declaring:
            _refuse_population_knob(f"{where} scans", scan.knob, panels)
            raise ValueError(
                f"{where} scans a knob which no part of the page declares; the "
                f"parts are {[panel.id for panel in panels]}."
            )
        try:
            values = scan.resolved(declaring[0][1]).values
        except ValueError as err:
            raise ValueError(f"{where}: {err}") from err
        for panel, knob in declaring:
            if isinstance(panel, Panel) and panel.simulation.output == "steps":
                raise ValueError(
                    f"{where} scans the panel '{panel.id}', which outputs the "
                    "steps of the integrator and runs no grid, which a scan is."
                )
            for value in values:
                problem = _no_value_of(knob, value)
                if problem:
                    raise ValueError(
                        f"{where} scans the value {value}, which is {problem} of "
                        f"the knob in the part '{panel.id}'."
                    )


def _check_drawing(
    model: str, app: App, shared: Mapping[str, Sequence[SharedKnob]]
) -> None:
    """Check the bindings of the drawing of an app against the knobs of its pages.

    An element of the figure of an app may follow a knob of the pages which
    show it (`sbmlsim.panel_drawing`), which the shell of the page sets, so its
    knob is a knob the shell of every such page owns and a value of a map or a
    show is a value of a choice of it, which the declaration cannot check,
    since the knobs are read from the SBML.

    Args:
        model: the model and the variant, which a problem names.
        app: the app, whose figure is not `None`.
        shared: the knobs the shell of every page owns, by the id of the page
            (`ModelEntry.shared`).

    Raises:
        ValueError: naming the page, the element, the attribute and the knob,
            see `sbmlsim.panel_drawing.check_drawing_knobs`.
    """
    if app.figure is None:
        return
    bindings = drawing_bindings(app.figure.svg)
    if not bindings:
        return
    for page in app.pages:
        if page.figure:
            check_drawing_knobs(
                bindings,
                {one.knob.id: one.knob for one in shared.get(page.id, ())},
                f"the page '{page.id}' of the app of {model}",
            )


def _refuse_population_knob(what: str, knob_id: str, parts: Sequence[PagePart]) -> None:
    """Refuse a knob of a page which only population panels of the page declare.

    A population panel (`sbmlsim.panel.PopulationPanel`) owns its knobs: they
    are the state its patients are drawn under, which it shows controls of
    itself, an optional one with its unknown state among them, and no shell of
    a page sets them (`_shared_knobs`). A scenario, a scan or a region of the
    figure of the page which names such a knob would set nothing a reader
    sees, so it is refused naming the page, the knob and the population
    panels.

    Args:
        what: the scenario, the scan or the region of the page with its verb,
            e.g. `The scenario 'a' of the page 'p' of the app of the model
            'm' in its variant 'v' sets`.
        knob_id: the id of the knob, which no other part of the page declares.
        parts: the parts of the page, in the order it shows them.

    Raises:
        ValueError: naming the page, the knob and the population panels, for a
            knob a population panel of the page declares.
    """
    owners = [
        part.id
        for part in parts
        if isinstance(part, PopulationPanel)
        and any(knob.id == knob_id for knob in part.knobs)
    ]
    if owners:
        raise ValueError(
            f"{what} the knob '{knob_id}', which only the population panels "
            f"{owners} of the page declare; a population panel owns its knobs, "
            "which no scenario, scan or region of a page sets."
        )


def _check_figure_population(
    model: str, app: App, pages: Mapping[str, Sequence[PagePart]]
) -> None:
    """Refuse a region of the figure which names a knob of a population panel alone.

    A region opens and prints knobs of every page which shows the figure
    (`sbmlsim.panel.App.figure_regions`), which the shell of the page sets, so
    a knob which only a population panel of such a page declares is refused,
    see `_refuse_population_knob`.

    Args:
        model: the model and the variant of the parts, which a problem names.
        app: the app.
        pages: the parts of every page by its id.

    Raises:
        ValueError: naming the region, the page, the knob and the population
            panels.
    """
    for page_id, key, knob_id in app.figure_regions():
        parts = pages.get(page_id, ())
        if not any(
            knob.id == knob_id
            for part in parts
            if not isinstance(part, PopulationPanel)
            for knob in part.knobs
        ):
            _refuse_population_knob(
                f"The region '{key}' of the figure of the app of {model} "
                f"opens on the page '{page_id}'",
                knob_id,
                parts,
            )


def _no_value_of(knob: Knob, value: float) -> str:
    """Tell why a value is no value of a knob, see `_check_scenarios` and `check_values`.

    Args:
        knob: the knob.
        value: the value, in the unit of the knob.

    Returns:
        What the value is not, e.g. `outside the bounds [10.0, 150.0]`, empty
        for a value of the knob: one within the bounds of a range knob, a stop
        or not, and one of the choices of a choice knob.
    """
    if knob.kind == "choice":
        choices = [choice.value for choice in knob.choices]
        return "" if value in choices else f"none of the choices {choices}"
    low, high = knob.min, knob.max
    if low is not None and high is not None and not low <= value <= high:
        return f"outside the bounds [{low}, {high}]"
    return ""


def _check_derived(entry: ModelEntry) -> None:
    """Check the targets and the derived targets of every panel of every variant.

    A formula of a derived target (`sbmlsim.panel.PanelSimulation.derived`)
    is math of PEtab, which the declaration does not parse, since
    `sbmlsim.panel` is pure data: it is compiled here, where the models of a
    service are registered, so a formula which is no math, which reads a
    symbol which is no knob of its panel, and a knob without a target which no
    formula reads, an input of nothing, are problems of the startup of the
    service and never of a request. The panels are the ones of every variant
    of the project (`sbmlsim.project.Project.panels_of`), whether an app shows
    them or not, since a request may name any variant; the SBML of each
    variant is read once.

    The targets of the knobs, the derived targets and the keys of `preinit`
    are checked here as well, against the entities of the model of the
    variant, which are read with its panels (`_check_entities`), and so are
    the derived targets against the rules of the model (`_check_ruled`); a
    hierarchical model, whose entities are the ones of its flattened model, is
    not checked.

    Args:
        entry: the model of the registry.

    Raises:
        ValueError: naming the model, the variant and the ids, for an id of
            more than one panel, map panel, live figure or population panel;
            naming the model,
            the variant, the panel, the target and the formula, for a formula
            which is no math of PEtab; naming them
            and the symbols, for a formula which reads a symbol which is no
            knob of its panel; naming the model, the variant, the panel and
            the knob, for a knob without a target which no formula reads; and
            naming the model, the variant, the panel and the id, for a target
            which is no entity of the model, see `_check_entities`; naming the
            target, the panel, the model, the variant and the rule, for a
            derived target an assignment or an algebraic rule gives the value
            of, see `_check_ruled`; naming the
            panel, the model and the variant, for a knob of a temperature
            whose conversion into its target is ambiguous, see
            `_check_temperatures`; naming the model, the variant and the
            panel, for limits or bands of its value axis which are no limits
            of the units its curves are delivered in and for an `x_max` past
            the end of its simulation, see `_check_limits`, which loads the
            model of a variant once for its first panel which declares limits.
        FileNotFoundError: if the SBML of a variant is no file.
    """
    for variant in entry.project.variants:
        entities = entry.project.model_entities(variant)
        ruled = entry.project.model_rules(variant)
        # a page names a panel, a map panel and a live figure by one id
        ids = [
            *entry.project.panels_of(variant),
            *entry.project.maps_of(variant),
            *entry.project.live_figures_of(variant),
            *entry.project.populations_of(variant),
        ]
        twice = sorted({one for one in ids if ids.count(one) > 1})
        if twice:
            raise ValueError(
                f"The model '{entry.id}' in its variant '{variant}' declares the ids "
                f"{twice} for more than one panel, map panel, live figure or "
                f"population panel; a page names each by its id."
            )
        panels = [
            *entry.project.panels_of(variant).values(),
            *(one.run_panel() for one in entry.project.maps_of(variant).values()),
        ]
        for figure in entry.project.live_figures_of(variant).values():
            # the knobs of a live figure set targets of the model, whose
            # simulations are derived where the figure is first served
            panels.append(
                Panel(
                    id=figure.id,
                    title=figure.title,
                    knobs=figure.knobs,
                    curves=(),
                    simulation=PanelSimulation(end=1.0),
                )
            )
        units: UnitsInformation | None = None
        model: SBMLModel | None = None
        for panel in panels:
            where = f" of the model '{entry.id}' in its variant '{variant}'"
            if entities is not None:
                _check_entities(panel, entities, where)
            if ruled is not None:
                _check_ruled(panel, ruled, where)
                if units is None and any(_temperature_target(k) for k in panel.knobs):
                    units = UnitsInformation.from_sbml(
                        entry.project.variant_path(variant)
                    )
                _check_temperatures(panel, units, where)
            formulas = _formulas(panel, where)
            _check_change_formulas(panel, entities, where)
            if _limited(panel):
                if model is None:
                    path = entry.project.variant_path(variant).resolve()
                    model = _load(entry, (entry.id, path), path, "").model
                try:
                    _check_limits(model, panel)
                except ValueError as err:
                    raise ValueError(
                        f"The model '{entry.id}' in its variant '{variant}': {err}"
                    ) from err
            read = {s for formula in formulas.values() for s in formula.symbols}
            read |= _dosing_knobs(panel) | _change_knobs(panel)
            for knob in panel.knobs:
                if knob.target is None and knob.id not in read:
                    raise ValueError(
                        f"The knob '{knob.id}' of the panel '{panel.id}'{where} sets "
                        f"no target, and no formula of its derived targets or of "
                        f"its changes, no state of a change and no dosing reads "
                        f"it; a knob without a target is an input of a formula, "
                        f"the state of a protocol of changes or a time of a dosing."
                    )


def _check_live(entry: ModelEntry) -> None:
    """Derive the live figures of every variant of a model, when a service starts.

    A live figure is derived from a run of its experiment
    (`ModelEntry.lives`), so a figure which cannot be derived, e.g. a curve of
    an observable or a knob which does not reproduce the experiment at its
    default, refuses the startup of the service, with a message which names
    the figure, and a request never runs an experiment.

    Args:
        entry: the model of the registry.

    Raises:
        sbmlsim.panel.ContractError: naming the model, the variant and the
            live figure, for a figure which cannot be derived.
    """
    for variant in entry.project.variants:
        if not entry.project.live_figures_of(variant):
            continue
        try:
            entry.lives(variant)
        except ContractError as err:
            raise ContractError(
                f"The model '{entry.id}' in its variant '{variant}': {err}"
            ) from err


def _check_populations(entry: ModelEntry) -> None:
    """Check the population panels of a model, when a service starts.

    Every population panel of every variant of the project, which a request
    may name whether the app of the model names it or not, is compiled and
    checked against the model of the variant it runs on, so a population
    which cannot run is a problem of the startup of the service and never of a
    request (`_check_population`): the variant a request names, and for a
    request without one, which reads the declaration of the default variant,
    the variant the panel declares (`PanelRunner.population_variant`). The
    model of a variant a population panel runs on is loaded once here, which
    is not the warm model of a runner. A project without variants has no
    population panels.

    Args:
        entry: the model of the registry.

    Raises:
        ValueError: naming the population panel, the model, the variant it
            runs on and the reason, see `_check_population`.
        FileNotFoundError: if the SBML of a variant is no file.
    """
    if not entry.project.variants:
        return
    default = entry.variant_name(None)
    models: dict[str, tuple[SBMLModel, Set[str] | None]] = {}
    for variant in entry.project.variants:
        for panel in entry.project.populations_of(variant).values():
            runs = {variant}
            if variant == default:
                # a request without a variant runs on the one the panel names
                runs.add(entry.variant_name(panel.simulation.variant) or variant)
            for run in sorted(runs):
                if run not in entry.project.variants:
                    raise ValueError(
                        f"The population panel '{panel.id}' of the model "
                        f"'{entry.id}' runs on the variant '{run}', which is none "
                        f"of the variants {list(entry.project.variants)} of its "
                        f"project."
                    )
                if run not in models:
                    models[run] = (
                        entry.project.load_model(run),
                        entry.project.model_entities(run),
                    )
                model, entities = models[run]
                try:
                    _check_population(model, panel, entities, run)
                except ValueError as err:
                    raise ValueError(
                        f"The population panel '{panel.id}' of the model "
                        f"'{entry.id}' in its variant '{run}': {err}"
                    ) from err


def _check_population(
    model: SBMLModel,
    panel: PopulationPanel,
    entities: Set[str] | None,
    variant: str,
) -> None:
    """Check a population panel against the model of a variant.

    The checks, in their order: a knob, the flag `known_<id>` of an optional
    knob, a draw or a scalar takes no id of the model, since a scalar reads a name of the panel inside of a reduction
    where the model would have a selection of that name; the population
    compiles (`sbmlsim.panel.PopulationPanel.compiled`) and every scalar is
    read against the knobs, the optional knobs, the draws, the earlier scalars
    and the output times of the simulation (`PopulationPanel.scalar_trees`);
    every selection a scalar reads is one of the model; every identifier of a
    formula of a target which is no knob, flag or draw is a constant
    parameter or a constant compartment of the model which no rule sets; the
    targets of the knobs, the
    derived targets, the `preinit` and the changes are entities of the model
    (`_check_entities`, not for a hierarchical model); the population SBML is
    written (`sbmlsim.serve.population.population_sbml`: the ids it adds,
    its targets and their cycles); and the unit of every scalar is delivered
    (`sbmlsim.serve.population.scalar_units`).

    Args:
        model: the model of the variant, as sbmlsim loads it.
        panel: the population panel.
        entities: the ids a pre-initialization of the model can set, `None`
            for a hierarchical model, see
            `sbmlsim.project.Project.model_entities`.
        variant: the name of the variant, the start of the model key.

    Raises:
        ValueError: naming the reason, see above.
    """
    import libsbml

    from sbmlsim.panel_sbml import rule_variables
    from sbmlsim.serve.population import population_sbml, scalar_units
    from sbmlsim.simulator.formula import tree_selections

    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(model.sbml)
    sbml_model: libsbml.Model = doc.getModel()
    named = [
        *(("knob", knob.id) for knob in panel.knobs),
        *(
            ("flag", KNOWN_SYMBOL.format(knob.id))
            for knob in panel.knobs
            if knob.optional
        ),
        *(("draw", name) for name in panel.population.names),
        *(("scalar", scalar.id) for scalar in panel.scalars),
    ]
    for kind, name in named:
        if sbml_model.getElementBySId(name) is not None:
            raise ValueError(
                f"the {kind} '{name}' takes an id of the model; a scalar reads "
                f"the {kind} by its name inside of a reduction, where it would "
                f"hide the selection '{name}' of the model, so it takes another "
                f"name."
            )
    compiled = panel.compiled()
    for scalar, tree in panel.scalar_trees():
        for selection in sorted(tree_selections(tree)):
            if not model.has_selection(selection):
                raise ValueError(
                    f"the scalar '{scalar.id}' reads '{selection}', which is no "
                    f"selection of the model."
                )
    ruled = rule_variables(sbml_model)
    for symbol in sorted(compiled.model_symbols):
        element = sbml_model.getElementBySId(symbol)
        constant = isinstance(
            element, (libsbml.Parameter, libsbml.Compartment)
        ) and bool(element.getConstant())
        if not constant or symbol in ruled:
            raise ValueError(
                f"a target of the population reads '{symbol}', which is no "
                f"constant parameter and no constant compartment of the model "
                f"which no rule sets."
            )
    if entities is not None:
        _check_entities(panel.run_panel(), entities, "", subject="it")
    _check_change_formulas(panel.run_panel(), entities, "")
    population_sbml(model.sbml, panel, variant)
    scalar_units(model, panel)


def _dosing_knobs(panel: Panel) -> set[str]:
    """Get the ids of the knobs of the times of the dosing protocols of a panel."""
    return {
        knob_id
        for dosing in panel.simulation.dosing
        for knob_id in (dosing.interval, dosing.duration)
        if knob_id is not None
    }


def _change_knobs(panel: Panel) -> set[str]:
    """Get the ids of the knobs which the changes of a panel depend on.

    They are the knobs of the state of a change (`sbmlsim.panel.PanelChange.at`)
    and the knobs a formula of a change reads, see `_change_formula_knobs`.
    """
    knobs = {knob.id for knob in panel.knobs}
    read: set[str] = set()
    for change in panel.simulation.changes:
        read.update(change.at or {})
        if change.formula is not None:
            read.update(_formula_symbols(change.formula) & knobs)
    return read


@lru_cache(maxsize=4096)
def _formula_symbols(formula: str) -> frozenset[str]:
    """Get the symbols a formula reads, compiled once per text.

    Raises:
        ValueError: for a formula which is no math of PEtab.
    """
    return frozenset(compile_formula(formula).symbols)


def _check_change_formulas(panel: Panel, entities: Set[str] | None, where: str) -> None:
    """Check the formulas of the changes of a panel, when the service starts.

    A formula of a change (`sbmlsim.panel.PanelChange.formula`) is math of
    PEtab over the knobs of the panel, the selections of the model and
    `time`: a formula which is no math, a symbol which is neither and a symbol
    which is both a knob and an entity of the model, whose meaning would be a
    guess, are problems of the startup and never of a request, and so is a
    formula which is no linear form of the state with constants of the knobs
    (`sbmlsim.simulator.formula.linear_forms`), which a page could not run as
    the service does from the static bundle of the panel
    (`sbmlsim.serve.export`). A hierarchical model, whose entities are not
    read (`entities` is `None`), has its symbols which are no knob checked by
    its first run.

    Args:
        panel: the panel.
        entities: the entities of the model, see `_check_entities`, `None` for a
            model whose entities are not read.
        where: the model and the variant of the panel, see `_formulas`.

    Raises:
        ValueError: naming the panel, the change and the formula, for a
            formula which is no math of PEtab and, with the reason, for one
            which is no linear form a page runs; naming them and the symbols,
            for a symbol which is no knob, no entity of the model and not
            `time`, and for a symbol which is a knob and an entity.
    """
    knobs = {knob.id for knob in panel.knobs}
    for change in panel.simulation.changes:
        if change.formula is None:
            continue
        what = (
            f"The formula '{change.formula}' of the change of '{change.target}' at "
            f"{change.time} of the panel '{panel.id}'{where}"
        )
        try:
            symbols = _formula_symbols(change.formula)
        except ValueError as error:
            raise ValueError(f"{what} is no math of PEtab: {error}") from error
        if entities is None:
            _check_change_form(change, knobs, what)
            continue
        both = sorted(symbols & knobs & entities)
        if both:
            raise ValueError(
                f"{what} reads {both}, which are knobs of the panel and entities "
                f"of the model; a formula reads a knob or an entity by its id, so "
                f"the two need ids of their own."
            )
        unknown = sorted(symbols - knobs - entities - {TIME})
        if unknown:
            raise ValueError(
                f"{what} reads {unknown}, which are no knobs of the panel and no "
                f"entities of the model; a formula of a change reads the knobs, "
                f"the parameters, species ('S' the amount, '[S]' the "
                f"concentration), compartments and species references of the "
                f"model and 'time'."
            )
        # last, so a misspelled knob is named as a symbol and not as a selection
        _check_change_form(change, knobs, what)


def _check_change_form(change: PanelChange, knobs: Set[str], what: str) -> None:
    """Check that a formula of a change is linear forms a page runs, see `linear_forms`.

    Args:
        change: the change, a change of a formula.
        knobs: the ids of the knobs of its panel.
        what: the formula, the change and the panel, which a problem names.

    Raises:
        ValueError: naming them and the reason, for a formula which is no
            linear form of the state with constants of the knobs; a formula
            too deep for the reader of its parse tree is refused alike.
    """
    try:
        linear_forms(str(change.formula), knobs, float(change.time))
    except ValueError as error:
        raise ValueError(
            f"{what} is no change a page runs as the service does, so the "
            f"static bundle of the panel could not carry it: {error}"
        ) from error


def _temperature_target(knob: Knob) -> bool:
    """Check whether a knob sets a target in a temperature of pint, e.g. °C or K.

    A unit id of the model is no unit of pint, so a knob in one is no
    temperature here; its conversion is checked by the first run of its panel.
    """
    return (
        knob.target is not None
        and knob.unit is not None
        and _temperature_knob(UnitsInformation({}), knob.unit)
    )


def _check_temperatures(
    panel: Panel, units: UnitsInformation | None, where: str
) -> None:
    """Check that every knob of a temperature of a panel converts into its target.

    A temperature in a unit with an offset converts as its target holds it,
    an absolute temperature or a reading on a scale, which the unit id of the
    target says (`knob_conversion`); a pairing whose meaning is ambiguous is a
    problem of the startup of the service and never of a request.

    Args:
        panel: the panel.
        units: the units of the model of the variant, `None` for a panel
            without a knob of a temperature.
        where: the model and the variant of the panel, which a problem names.

    Raises:
        ValueError: naming the panel, the model and the variant, see
            `knob_conversion`, and for the dose of a dosing in a unit with an
            offset.
    """
    if units is None:
        return
    doses = {dosing.dose for dosing in panel.simulation.dosing}
    for knob in panel.knobs:
        if not _temperature_target(knob):
            continue
        try:
            _conversion(units, knob)
            if knob.id in doses and knob.unit and _has_offset(units, knob.unit):
                raise ValueError(
                    f"The knob '{knob.id}' is the dose of a dosing in '{knob.unit}', "
                    f"a unit with an offset, and a dose is added to its target, "
                    f"which a unit with an offset cannot be."
                )
        except ValueError as err:
            raise ValueError(f"The panel '{panel.id}'{where}: {err}") from err


def _check_ruled(panel: Panel, ruled: Mapping[str, str], where: str) -> None:
    """Check that no derived target of a panel is an entity a rule gives the value of.

    A derived target is a value of the pre-initialization, which the engine
    refuses for the variable of an assignment rule and an entity an algebraic
    rule determines on every request of the panel, and which the bundle of
    the panels carries as an initial assignment, which is not the value of
    such an entity either (`sbmlsim.serve.export`); it is refused once, when
    the service starts, with the entities of the rules read from the SBML of
    the variant (`sbmlsim.panel_sbml.rule_variables`), which the export reads
    alike. The variable of a rate rule is a derived target: its initial value
    is the start of its integration.

    Args:
        panel: the panel.
        ruled: the kind of the rule by the id of every such entity, see
            `sbmlsim.project.Project.model_rules`.
        where: the model and the variant of the panel, see `_check_entities`.

    Raises:
        ValueError: naming the target, the panel, the model, the variant and
            the kind of the rule, for a derived target a rule gives the value
            of.
    """
    for target in panel.simulation.derived:
        kind = ruled.get(target)
        if kind is not None:
            raise ValueError(
                f"The derived target '{target}' of the panel '{panel.id}'{where} "
                f"is set by an {kind} of the model, so a value before the "
                f"initialization is not its value; a derived target is an "
                f"entity which a rate rule, a reaction, an event or nothing "
                f"changes."
            )


def _check_entities(
    panel: Panel, entities: Set[str], where: str, *, subject: str | None = None
) -> None:
    """Check that a panel sets entities of its model and no other ids.

    The targets of the knobs, the derived targets and the keys of `preinit`
    of a panel are the values of a pre-initialization, which the simulator
    refuses for an id which is no entity of the model, e.g. a typo, on every
    request of the panel; it is refused once, when the service starts,
    against the entities read from the SBML of the variant
    (`sbmlsim.project.Project.model_entities`).

    Args:
        panel: the panel.
        entities: the ids a pre-initialization of the model can set, see
            `sbmlsim.panel_sbml.ModelPanels.entities`.
        where: the model and the variant of the panel, which a problem names
            after the panel, e.g. ` of the model 'hctz' in its variant
            'default'`.
        subject: what a problem starts with, the panel and `where` without,
            e.g. `it` for a caller which names the panel itself.

    Raises:
        ValueError: naming the panel, the model, the variant, what sets the id
            and the id, for an id which is no entity of the model.
    """
    who = f"The panel '{panel.id}'{where}" if subject is None else subject
    targets = [
        *(
            (f"the target of the knob '{knob.id}'", knob.target)
            for knob in panel.knobs
            if knob.target is not None
        ),
        *(("a derived target", target) for target in panel.simulation.derived),
        *(("a target of the preinit", target) for target in panel.simulation.preinit),
        *(
            ("a target of a dosing", dosing.target)
            for dosing in panel.simulation.dosing
        ),
        *(
            ("a target of a change", change.target)
            for change in panel.simulation.changes
        ),
    ]
    for what, target in targets:
        if target not in entities:
            raise ValueError(
                f"{who} sets '{target}', {what}, which is "
                f"no entity of the model: a target is a parameter, a species, a "
                f"compartment or a species reference of the model, or '[S]', the "
                f"concentration of a species 'S'."
            )


def _shared_knobs(
    model: str,
    page_id: str,
    panels: Sequence[PagePart],
    named: Set[str] = frozenset(),
) -> tuple[SharedKnob, ...]:
    """Get the knobs the panels of a page share, and check they declare them alike.

    An app shows one control for a knob id which more than one panel of a page
    declares and sets every one of those panels from it, so the declarations of
    that id must be one declaration: two panels which gave it other bounds, an
    other default or an other target would be set from a control which is
    right for one of them only. The declarations are compared field for field,
    and the fields which differ are named. The same id on different pages is
    no such knob, since a page shows its own controls.

    A knob a scenario of the page sets (`named`) is a knob of the page whether
    one panel declares it or more, since the shell sets it, see
    `ModelEntry.shared`.

    The knobs of a population panel are its own (`sbmlsim.panel.PopulationPanel`):
    it shows their controls itself, so it shares none with the other panels
    of its page, and the same id is two knobs, see `_refuse_population_knob`.

    The shared knobs are listed in the order the first panel which declares one
    lists them: the panels are walked in the order of the page and the knobs of
    each in the order of its declaration.

    Args:
        model: the model and the variant of the panels, which a problem
            names, e.g. `the model 'hctz' in its variant 'default'`.
        page_id: the id of the page.
        panels: the panels of the page, in the order it shows them, each once.
        named: the ids of the knobs the scenarios of the page set.

    Returns:
        The knobs more than one of the panels declares and the knobs of
        `named` which a panel declares, with the panels which declare each.

    Raises:
        ValueError: naming the model, the variant, the page, the knob id, the
            two panels and the fields, for a knob id which two panels of the
            page declare differently.
    """
    first: dict[str, tuple[PagePart, Knob]] = {}
    declaring: dict[str, list[PagePart]] = {}
    for panel in panels:
        if isinstance(panel, PopulationPanel):
            # the knobs of a population panel are its own, see
            # `_refuse_population_knob`
            continue
        for knob in panel.knobs:
            seen = first.setdefault(knob.id, (panel, knob))
            declaring.setdefault(knob.id, []).append(panel)
            other_panel, other = seen
            fields = [
                name
                for name in type(knob).model_fields
                if getattr(knob, name) != getattr(other, name)
            ]
            if fields:
                raise ValueError(
                    f"The page '{page_id}' of the app of {model} "
                    f"shows the panels '{other_panel.id}' and '{panel.id}', which "
                    f"declare the knob '{knob.id}' differently ({', '.join(fields)}); "
                    "the panels of a page share a knob they both declare, so they "
                    "must declare it alike."
                )
    return tuple(
        SharedKnob(knob=knob, panels=tuple(declaring[knob_id]))
        for knob_id, (_, knob) in first.items()
        if len(declaring[knob_id]) > 1 or knob_id in named
    )


@dataclass(frozen=True)
class GridAxis:
    """An axis of the grid a run of a panel covered, one of its knobs.

    Attributes:
        id: the id of the knob of the axis.
        label: the knob as it is shown.
        unit: the unit of the values, the one the knob declares or else the
            unit of its target in the model.
        values: the values of the knob the run covered, in their order.
    """

    id: str
    label: str
    unit: str | None
    values: tuple[float, ...]


@dataclass(frozen=True)
class DeliveredUnit:
    """A unit a panel is delivered in: the text it reports and that unit.

    A panel declares a unit as text, e.g. `uM`, which may be a unit id of its
    model, e.g. `mmole_per_l`: the text is resolved in the registry of the
    model (`sbmlsim.model.model_sbml.SBMLModel.Q`), which is the only registry
    which knows these ids, and the values are converted with the resolved unit
    while a result reports it in the short form of pint (`shown_unit`), the
    form the axes of the figures of sbmlsim name a unit in, see the module.

    Attributes:
        text: the unit as the panel declares it or as the model gives it, in
            the short form of pint (`hr` is `h`, `uM` is `μM`, `mmole/liter`
            is `mmol/l`), which a result reports, e.g. `PanelResult.units`
            and `sbmlsim.serve.data.PanelSeries.unit`; empty for values which
            carry no unit, which both of them report as `None`.
        unit: that unit, the one the values are converted to, `None` for
            values which carry none (`UNITLESS`), which are delivered as they
            are and whose dataset must carry none either.
    """

    text: str
    unit: PlainUnit | None


#: the unit of values which carry none: a curve whose selection the model has
#: no unit for and a model whose time has no unit. They are delivered as they
#: are and the dataset of a series under them must carry no unit either, see
#: `sbmlsim.serve.data`.
UNITLESS: Final = DeliveredUnit(text="", unit=None)


@dataclass(frozen=True)
class PanelUnits:
    """The units the x and the study data of a panel are delivered in.

    Attributes:
        x: the unit of the x of a run of the panel and of the times of its
            study data, `UNITLESS` for a model whose time has no unit and a
            panel which declares none.
        series: the unit of every series of the study data of the panel, by
            the id of the series: the unit of the curve it belongs under
            (`curve_unit`), `UNITLESS` for a curve the model gives no unit
            and `None` for a series whose own `id` is no curve of the panel,
            which is delivered in the unit of its own dataset.
    """

    x: DeliveredUnit
    series: Mapping[str, DeliveredUnit | None]


@dataclass(frozen=True)
class CurveBand:
    """The band of one curve of one point of the grid, see `PanelBand`.

    Attributes:
        low: the lower end of the band at every output time, `NaN` at a time
            at which no draw integrated.
        high: the upper end, as `low`.
    """

    low: tuple[float, ...]
    high: tuple[float, ...]


@dataclass(frozen=True)
class PanelBand:
    """The band of the draws of the uncertainty of a run, see `PanelResult`.

    Attributes:
        draws: the draws the band is the percentiles of, the first ones of the
            sample of the model.
        fit: the fit the uncertainty of the parameters comes from, empty for a
            model whose uncertainties carry no name, see `uncertainty_name`.
        level: the level of the band, the one the panel declares.
        band: the band of every curve, one per point of the grid in C order.
        curves: the curve of every draw, a row per draw in the order of the
            sample, for a run of one point alone, where their size is bounded;
            `None` for a run over a grid, where the band travels alone.
        failed: the flat indices in C order of the draws which did not
            integrate, over the points of the grid and their draws, and which
            are no member of the percentiles.
        noise: the fitted noise of the observations of every curve whose
            observable has an error model of an adopted fit, `a` in the unit
            of the curve, see `panel_noise`.
        prediction: the prediction band of the observations of every curve of
            `noise`, one per point of the grid in C order: the quantiles of
            the level of the mixture of its noise over the draws, see
            `sbmlsim.fit.error_model.ObservationNoise.prediction_band`.
    """

    draws: int
    fit: str
    level: float
    band: Mapping[str, tuple[CurveBand, ...]]
    curves: Mapping[str, list[list[float]]] | None
    failed: tuple[int, ...]
    noise: Mapping[str, ObservationNoise] = field(default_factory=dict)
    prediction: Mapping[str, tuple[CurveBand, ...]] = field(default_factory=dict)


@dataclass(frozen=True)
class PanelResult:
    """The result of a run of a panel, see the module.

    Attributes:
        x: the output times, in the unit `units[X]` names: the `x_unit` the
            panel declares, else the time unit of the model.
        dims: the axes of the grid, empty for a run of one point.
        curves: the values of every declared curve, a row per point of the
            grid in C order.
        units: the unit of every curve and, under `X`, of the x, `None` for
            values which carry none, as `sbmlsim.serve.data.PanelSeries.unit`
            and `x_unit` of the study data of the same panel are, so the two
            sides of an axis state one unit.
        failed: the flat indices in C order of the points which did not
            integrate, whose rows are `NaN`.
        uncertainty: the band of the draws a request asked for, `None` for a
            run of the curves alone, see `PanelBand`.
        interrupted: whether a point of the curves or a draw of the band may
            have failed by the wall clock deadline of the runtime, see
            `interrupted`: a failure of the load of the machine and not of the
            model, so the service keeps the answer in no cache.
    """

    x: tuple[float, ...]
    dims: tuple[GridAxis, ...]
    curves: Mapping[str, list[list[float]]]
    units: Mapping[str, str | None]
    failed: tuple[int, ...]
    uncertainty: PanelBand | None = None
    interrupted: bool = False


#: the key of a warm model: the id of its entry and the SBML file it is loaded
#: from, so that the default variant and its name are one model
type _WarmKey = tuple[str, Path]


@dataclass(frozen=True)
class _Warm[K]:
    """A loaded model with its simulator and the lock of its runs.

    Attributes:
        key: the key the model is kept under: the model id and the SBML file
            of the model of a variant (`_WarmKey`), and the sha256 of the
            text and the settings of the simulator of a population SBML.
        sha256: the sha256 of the SBML the model was loaded from.
        model: the model, in the engine core.
        simulator: the serial simulator of the settings of the project.
        lock: the lock a run of the model holds, see the module.
    """

    key: K
    sha256: str
    model: SBMLModel
    simulator: Simulator
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass(frozen=True)
class _Resolved:
    """The scan of a request of a panel, see `_scan`.

    Attributes:
        scan: the scan.
        axes: the axes of its grid, one per knob of the grid in the order of
            the knobs of the panel.
        preinit: the values of the pre-initialization by their target, in the
            order of the targets, which the simulation gets them in.
        grid: the values of the dimension of the grid by their target, in the
            order of the targets, which the dimension gets them in, empty for
            a request of a point.
        doses: the doses of the dosing protocols after their first one, per
            point of the grid (one for a request of a point), each the target,
            its times and the increment of a dose in the unit of the model;
            empty for a panel without a dosing protocol, see `_doses`.
        sample: the draws of the uncertainty by their target, in the units of
            the model, the last dimension of the scan; empty for a run of the
            curves alone, see `_sample`.
        changes: the changes of the simulation per point of the grid, one for
            a request of a point and for a grid whose points run the same
            changes, see `point_changes`.
    """

    scan: Scan
    axes: tuple[GridAxis, ...]
    preinit: Mapping[str, Any]
    grid: Mapping[str, Any]
    doses: tuple[tuple[tuple[str, tuple[float, ...], float], ...], ...] = ()
    sample: Mapping[str, Any] = field(default_factory=dict)
    changes: tuple[tuple[PointChange, ...], ...] = ()


@dataclass(frozen=True)
class _Run:
    """A run of a scan which the panels of its simulation share, see the module.

    Attributes:
        result: the result of the scan.
        selections: the selections the result keeps, the curves of every panel
            of the simulation which the model can select.
    """

    result: ScanResult
    selections: frozenset[str]


class PanelRunner:
    """Runs the panels of the models of a registry, see the module.

    Attributes:
        registry: the models a request may name.
    """

    def __init__(
        self,
        registry: ModelRegistry,
        max_run_bytes: int = MAX_RUN_BYTES,
        max_waiting: int = MAX_WAITING,
    ) -> None:
        """Create a runner of the models of a registry, which loads none yet.

        Args:
            registry: the models a request may name.
            max_run_bytes: the bytes of the runs the runner keeps for the
                panels which share them, see the module; 0 shares none, so
                every request runs the scan of its panel with the curves of
                that panel alone.
            max_waiting: the requests of one model id which may be in the
                runner at once, see `MAX_WAITING`.

        Raises:
            ValueError: for a negative number of bytes of runs and for fewer
                than one request of a model.
        """
        if max_run_bytes < 0:
            raise ValueError(
                f"A runner keeps no negative number of bytes of runs: {max_run_bytes}."
            )
        if max_waiting < 1:
            raise ValueError(
                f"A runner takes at least one request of a model, not {max_waiting}."
            )
        self.registry = registry
        self._max_waiting = max_waiting
        #: the requests of every model id which are in the runner, see
        #: `admitted`
        self._in_runner: dict[str, int] = {}
        #: the lock of `_in_runner`, never held over anything slow
        self._admission = threading.Lock()
        #: the slots this thread holds by model id, which make `admitted`
        #: re-entrant: a caller which holds one around its own work calls
        #: `run` inside it, and that run takes no second slot
        self._held = threading.local()
        #: the sha256 of every SBML file by its resolved path, see `sha256`
        self._hashes: dict[Path, str] = {}
        #: the warm model of every model id and SBML file, see `_warm_model`
        self._warm: dict[_WarmKey, _Warm[_WarmKey]] = {}
        #: the lock of the load of one such key, see `_warm_model`
        self._loads: dict[_WarmKey, threading.Lock] = {}
        #: the population SBML of every population panel and the units of its
        #: scalars, by the key of `_population_warm`
        self._population_models: dict[
            str, tuple[PopulationModel, dict[str, tuple[DeliveredUnit, float]]]
        ] = {}
        #: the warm model of every population SBML by the sha256 of its text
        #: and the settings of its simulator, see `_population_warm`
        self._population_warms: dict[str, _Warm[str]] = {}
        #: the lock of the load of one such key, see `_population_warm`
        self._population_loads: dict[str, threading.Lock] = {}
        #: the runs the panels of a simulation share by `_run_key`, `None` for
        #: a runner which shares none
        self._runs: BoundedCache[_Run] | None = (
            BoundedCache(max_run_bytes, _run_bytes, what="run")
            if max_run_bytes
            else None
        )

    def __repr__(self) -> str:
        """Get the representation."""
        return f"PanelRunner({self.registry!r})"

    def sha256(self, path: Path) -> str:
        """Get the sha256 of an SBML file, the one source of it in the service.

        A file is hashed once, when it is first asked for, and the hash is
        kept for the life of the runner: the hash of a request
        (`sbmlsim.serve.app`), the provenance of its answer and the key of the
        warm model which runs it (`_load`) are this one value, so a file which
        is rewritten while the service runs never gives a request the hash of
        another file than the model it simulates. A rewritten model is served
        by a service which is started again.

        Args:
            path: the resolved path of the SBML file.

        Returns:
            The sha256 of the file as it was when it was first asked for.
        """
        sha = self._hashes.get(path)
        if sha is None:
            # `setdefault`, so two threads which hash one file at once agree
            sha = self._hashes.setdefault(path, file_sha256(path))
        return sha

    @contextmanager
    def admitted(self, model_id: str) -> Generator[None]:
        """Admit a request of a model into the runner, see the module.

        A caller which does work of its own with the result, e.g. a route
        which builds and encodes the body of its answer, holds this around
        that work as well, so the threads a model holds are the ones the
        bound allows: the slot was released when the scan returned and a model
        could hold about twice the threads of its bound while the answers were
        built (#521). It is re-entrant per thread, so a `run` inside such a
        block takes no second slot and never waits for the caller's own.

        Args:
            model_id: the id of the model of the request.

        Yields:
            Nothing; the request is in the runner until the block ends.

        Raises:
            ModelBusy: if the model has `max_waiting` requests in the runner,
                at once and before anything is loaded or waited for.
        """
        held: dict[str, int] = self._held.__dict__.setdefault("models", {})
        if held.get(model_id, 0):
            held[model_id] += 1
            try:
                yield
            finally:
                held[model_id] -= 1
            return
        with self._admission:
            count = self._in_runner.get(model_id, 0)
            if count >= self._max_waiting:
                raise ModelBusy(
                    f"The model '{model_id}' has {count} requests in the runner."
                )
            self._in_runner[model_id] = count + 1
        held[model_id] = 1
        try:
            yield
        finally:
            held[model_id] -= 1
            with self._admission:
                self._in_runner[model_id] -= 1

    def run(
        self,
        model_id: str,
        panel: Panel,
        values: Mapping[str, float],
        grid: Mapping[str, GridPoints],
        variant: str | None = None,
        draws: int = 0,
    ) -> PanelResult:
        """Run a panel of a model at a point of its knobs or over a grid.

        A knob of `grid` is an axis of the result, of the points of
        `Knob.values(n)` or of the values it is given (`grid_values`); every other knob is set to its value in `values` or
        else to its `default`, over the pre-initialization the panel declares.
        The axes are in the order of the knobs of the panel, so the result does
        not depend on the order of a request.

        The scan of the state is run once for every panel of the variant which
        shares the simulation of the panel, with the curves of all of them,
        and a state which ran already is read out of that run, see the module.

        Args:
            model_id: the id of the model, see `ModelRegistry`.
            panel: the panel, e.g. `ModelRegistry.panel(model_id, panel_id)`.
            values: the value of a knob by its id, in the unit of the knob.
            grid: the points of a knob of the grid by its id, a count or
                the values, see `grid_values`.
            variant: the variant of the model to simulate, the one the panel
                declares without.
            draws: the draws of the uncertainty of the panel to run next to
                its curves, at most the `max_draws` it declares; `0` runs the
                curves alone and is what a panel without an uncertainty runs
                whatever it is asked for.

        Returns:
            The result, see `PanelResult`; a point which did not integrate is
            `NaN` and its flat index is in `failed`, and the band of the draws
            is `uncertainty`.

        Raises:
            UnknownModel: for a model which is not served.
            UnknownKnob: naming the ids, if `values` or `grid` name something
                which is no knob of the panel; it is raised before a model is
                loaded, so a request which names one costs nothing.
            UnknownVariant: for a variant the project does not have, also
                before a model is loaded.
            ModelBusy: for a model which has as many requests in the runner
                as it may, see the module; before a model is loaded.
            SeedError: naming the panel and the draws, for a model with draws
                of distrib and a panel without a seed, see `check_seed`.
            ValueError: for a grid of fewer than one point, see `Knob.values`;
                naming both units, for an `x_unit` of the panel which is no
                time unit of the model, see `_times`, and for a unit of a
                curve which is no unit of its values, see `curve_unit`;
                naming the panel, for limits of its axes which are no limits
                of the units it is delivered in, see `_check_limits`; for
                more draws than the panel declares, and for a panel whose
                model has no parameter with a distribution. The limits of a
                request (`sbmlsim.panel.MAX_KNOBS`, `MAX_GRID`) are checked
                where a request is read.
        """
        entry = self.registry.entry(model_id)
        check_knobs(panel, values, grid)
        check_variant(entry, variant)
        name = panel.simulation.variant if variant is None else variant
        with self.admitted(entry.id):
            return self._run_admitted(
                entry, panel, values, grid, name, check_draws(panel, draws)
            )

    def _run_admitted(
        self,
        entry: ModelEntry,
        panel: Panel,
        values: Mapping[str, float],
        grid: Mapping[str, GridPoints],
        name: str | None,
        draws: int = 0,
    ) -> PanelResult:
        """Run a panel of a request which was admitted into the runner, see `run`.

        The curves of a request and the draws of its band are two runs: the
        curves are the model at its own parameters and are shared with every
        request of that state, whatever draws it asks for, and the draws are a
        run of their own, shared with every request which asks for the same
        ones (`_run_key`).

        Args:
            entry: the entry of the model.
            panel: the panel.
            values: the value of a knob by its id.
            grid: the points of a knob of the grid by its id.
            name: the variant of the model to simulate.
            draws: the draws of the uncertainty to run, `0` for none, as
                `check_draws` resolved them.

        Returns:
            The result, see `run`.
        """
        model_id = entry.id
        warm = self._warm_model(entry, name)
        _check_limits(warm.model, panel)
        check_seed(warm.model, panel)
        with warm.lock:
            curves = [curve.id for curve in panel.curves]
            runs = self._runs
            shares = runs is not None

            def ran(resolved: _Resolved) -> ScanResult:
                """Run a resolved scan, or read it out of the run it shares."""
                if runs is None or not shares:
                    return _run(warm, panel, resolved.scan, curves)
                key = _run_key(warm, entry, panel, resolved)
                stored = runs.get(key)
                if stored is not None and stored.selections.issuperset(curves):
                    logger.debug(
                        "The panel '%s' of the model '%s' is read out of the run '%s'.",
                        panel.id,
                        model_id,
                        key,
                    )
                    return stored.result
                selections = _selections(
                    warm.model, panel, entry.project.panels_of(name).values()
                )
                # the curves of the run it replaces as well, so the panels
                # which read that run read this one and two groups of one
                # state do not replace each other's run back and forth
                if stored is not None:
                    selections += sorted(stored.selections.difference(selections))
                ran_result = _run(warm, panel, resolved.scan, selections)
                if not interrupted(ran_result):
                    # a run a deadline interrupted is run again by the next
                    # request of its state, see `interrupted`
                    runs.store(
                        key, _Run(result=ran_result, selections=frozenset(selections))
                    )
                return ran_result

            resolved = _scan(warm.model, panel, values, grid)
            result = _result(warm.model, panel, resolved.axes, ran(resolved))
            declared = panel.simulation.uncertainty
            if draws == 0 or declared is None:
                return result
            path = warm.key[1]
            sample = _sample(path, declared.max_draws, declared.seed)
            drawn = _scan(
                warm.model,
                panel,
                values,
                grid,
                sample={
                    target: numbers[:draws] for target, numbers in sample.values.items()
                },
            )
            points = math.prod(len(axis.values) for axis in resolved.axes)
            drawn_result = ran(drawn)
            return replace(
                result,
                interrupted=result.interrupted or interrupted(drawn_result),
                uncertainty=_band(
                    warm.model,
                    panel,
                    declared,
                    drawn_result,
                    points=points,
                    draws=draws,
                    times=len(result.x),
                    fit=sample.fit,
                    noise=panel_noise(entry.noise(), warm.model, panel),
                ),
            )

    def units(
        self, entry: ModelEntry, panel: Panel, variant: str | None = None
    ) -> PanelUnits:
        """Get the units a panel is delivered in, see `PanelUnits`.

        The x is the one `PanelResult.units[X]` of a run of the panel names,
        and every unit is resolved in the registry of the warm model of the
        entry, the model a run of the panel integrates on, so the study data
        of a panel (`sbmlsim.serve.data.panel_data`) is delivered on the axis
        of its curves and in their units whatever the declaration names.

        Args:
            entry: the entry of the model, the one the caller holds.
            panel: the panel.
            variant: the variant of the model whose units are resolved, the
                one the panel declares without, as for `run`.

        Returns:
            The units, see `PanelUnits`.

        Raises:
            ValueError: naming both units, for an `x_unit` which is no time
                unit of the model, see `_x_unit`, or for a unit of a curve
                which is no unit of its values, see `curve_unit`; naming the
                series and its unit, for a unit of a series which is no unit
                of pint and none of the model; naming the panel, for y limits
                of curves which are delivered in different units and for an
                `x_max` past the end of its simulation, see `_check_limits`;
                if the project of the entry has no model variants.
            KeyError: for a variant the project does not have.
            ModelBusy: for a model which has as many requests in the runner
                as it may, see the module, since a cold model is loaded here.
        """
        with self.admitted(entry.id):
            warm = self._warm_model(
                entry, panel.simulation.variant if variant is None else variant
            )
            return _panel_units(warm.model, panel)

    def model(self, entry: ModelEntry, variant: str | None = None) -> SBMLModel:
        """Get the warm model of a variant of an entry, which a run integrates on.

        It is for reading the model, its SBML, its units and the tolerances
        of its integrator, e.g. by the export of a static bundle
        (`sbmlsim.serve.export`); a caller never simulates it, which a run
        does under the lock of the model alone.

        Args:
            entry: the entry of the model, the one the caller holds.
            variant: the variant of the model, its default variant without.

        Returns:
            The model, in the engine core, with the integrator settings of its
            simulator.

        Raises:
            ValueError: if the project of the entry has no model variants.
            KeyError: for a variant the project does not have.
            ModelBusy: for a model which has as many requests in the runner
                as it may, see the module, since a cold model is loaded here.
        """
        with self.admitted(entry.id):
            return self._warm_model(entry, variant).model

    def population(
        self,
        entry: ModelEntry,
        panel: PopulationPanel,
        values: Mapping[str, float | None],
        scan: float,
        variant: str | None = None,
    ) -> PopulationResult:
        """Run the patients of a population panel at one value of its scan.

        The state of the knobs is `sbmlsim.serve.population.population_state`:
        the knob of the scan at `scan`, a knob of `values` at its value, an
        optional knob left out or `None` unknown (its flag 0, its value its
        default) and every other knob at its default. It is the
        pre-initialization of one `Simulation` of the explicit output times of
        the panel and the changes of the state (`point_changes`): the target of
        a knob at `value * factor + offset` (`knob_conversion`), the parameter
        of a knob a formula reads at its number, the flag of every optional
        knob and the `preinit` of the simulation, on the population SBML of
        the panel (`population_model`), whose initial assignments give the
        draws and the targets of every patient. The patients are one
        `Dimension` of the scores of the seed of the population
        (`sbmlsim.serve.population.population_scores`); the scalars are
        computed from the selections they read at the output rows and the
        draws at the first row (`sbmlsim.serve.population.population_scalars`)
        and delivered in their units (`sbmlsim.serve.population.scalar_units`).

        Args:
            entry: the entry of the model, the one the caller holds.
            panel: the population panel, e.g. `ModelRegistry.population`.
            values: the value of a knob by its id, in the unit of the knob,
                `None` for an optional knob which is unknown.
            scan: the value of the knob of the scan, one of the values of the
                scan.
            variant: the variant of the model to simulate, the one the panel
                declares without.

        Returns:
            The result; a patient which did not integrate is `NaN` in every
            scalar and draw and its index is in `failed`, never an exception.
            A scalar of a patient which integrated may be `NaN` as well
            (`null` on the wire) where its reduction is undefined, e.g. no
            positive value in the window of a loglinear fit; such a patient is
            not in `failed`.

        Raises:
            UnknownKnob: naming the ids, for an id of no knob of the panel,
                before a model is loaded.
            KnobValueError: for a value the state refuses, see
                `sbmlsim.serve.population.population_state`, before a model is
                loaded.
            UnknownVariant: for a variant the project does not have, also
                before a model is loaded.
            ModelBusy: for a model which has as many requests in the runner
                as it may, see the module; before a model is loaded.
            SeedError: naming the panel and the draws, for a model with draws
                of distrib and a panel without a seed, see `check_seed`.
            ValueError: the errors of `population_model`, which the registry
                of a service refuses when it starts (`_check_populations`).
        """
        from sbmlsim.serve import population as populations

        state = populations.population_state(panel, values, scan)
        check_variant(entry, variant)
        with self.admitted(entry.id):
            start = perf_counter()
            name = self.population_variant(entry, panel, variant)
            population, units, warm = self._population_warm(entry, panel, name)
            check_seed(warm.model, panel)
            run_panel = panel.run_panel()
            preinit: dict[str, Any] = dict(panel.simulation.preinit)
            for knob in panel.knobs:
                if knob.target is not None:
                    factor, offset = knob_conversion(warm.model, knob)
                    preinit[knob.target] = state.numbers[knob.id] * factor + offset
            for knob_id, parameter in population.knobs.items():
                preinit[parameter] = state.numbers[knob_id]
            for knob_id in panel.compiled().optional:
                preinit[population.known[KNOWN_SYMBOL.format(knob_id)]] = state.known[
                    knob_id
                ]
            simulation = Simulation(
                start=panel.simulation.start,
                end=panel.simulation.end,
                preinit_changes=dict(sorted(preinit.items())),
                changes=_panel_changes(point_changes(run_panel, state.numbers)),
                times=[float(time) for time in panel.simulation.times],
                time_shift=panel.simulation.time_shift,
                # the patient `i` draws from `child_seed(seed, i)`
                seed=panel.simulation.seed,
            )
            scores = populations.population_scores(panel)
            patients = Dimension(
                _POPULATION_DIMENSION,
                values={
                    parameter: scores[:, k]
                    for k, parameter in enumerate(population.scores)
                },
            )
            with warm.lock:
                result = warm.simulator.run(
                    warm.model,
                    Scan(simulation, [patients]),
                    keep=[curve.id for curve in run_panel.curves],
                    on_error="flag",
                    progress=False,
                )
            n = scores.shape[0]
            index = _row_index(run_panel, result)
            rows = {
                curve.id: _curve_values(warm.model, curve, result, index).reshape(n, -1)
                for curve in run_panel.curves
            }
            status = result.ds.get(STATUS)
            failed: tuple[int, ...] = (
                ()
                if status is None
                else tuple(
                    int(k) for k in np.flatnonzero(np.asarray(status.values).ravel())
                )
            )
            draws = {
                draw: np.array(rows[parameter][:, 0], dtype=float)
                for draw, parameter in population.draws.items()
            }
            derived = populations.population_scalars(
                panel, state, {s: rows[s] for s in panel.selections()}, draws
            )
            scalars: dict[str, np.ndarray] = {}
            for scalar_id, numbers in derived.items():
                factor = units[scalar_id][1]
                scalars[scalar_id] = numbers * factor if factor != 1.0 else numbers
            for values_of in (*scalars.values(), *draws.values()):
                values_of[list(failed)] = np.nan
            return populations.PopulationResult(
                scan=float(scan),
                scalars=scalars,
                draws=draws,
                failed=failed,
                patients=n,
                units={scalar_id: unit for scalar_id, (unit, _) in units.items()},
                model_sha256=population.sha256,
                variant=name,
                seconds=perf_counter() - start,
                interrupted=interrupted(result),
            )

    def population_model(
        self, entry: ModelEntry, panel: PopulationPanel, variant: str | None = None
    ) -> tuple[PopulationModel, SBMLModel]:
        """Get the population SBML of a population panel and its warm model.

        The population SBML is the one of `sbmlsim.serve.population.population_sbml`
        of the SBML of the variant as sbmlsim loads it, built once per panel
        and variant, and its model is loaded with `load_model` in the engine
        core with the integrator settings of the project and kept under the
        sha256 of its text (and the settings of its simulator), so two
        population panels of one SBML share it, as `_warm_model` keeps the
        model of a variant; every run of it holds its lock.

        Args:
            entry: the entry of the model, the one the caller holds.
            panel: the population panel.
            variant: the variant of the model, the one the panel declares
                without.

        Returns:
            The population SBML and its warm model, which a caller reads and
            never simulates.

        Raises:
            ValueError: the errors of `population_sbml` and of
                `sbmlsim.serve.population.scalar_units`; if the project of the
                entry has no model variants.
            KeyError: for a variant the project does not have.
            ModelBusy: for a model which has as many requests in the runner
                as it may, see the module, since a cold model is loaded here.
        """
        with self.admitted(entry.id):
            name = self.population_variant(entry, panel, variant)
            population, _, warm = self._population_warm(entry, panel, name)
            return population, warm.model

    def population_variant(
        self, entry: ModelEntry, panel: PopulationPanel, variant: str | None = None
    ) -> str:
        """Get the variant a run of a population panel simulates, the one place it is resolved.

        A route resolves it once per request and passes the name on, so the
        variant of the hash of the request (`sbmlsim.serve.app`), of the
        population SBML and of the run are one; a resolved name resolves to
        itself.

        Args:
            entry: the entry of the model.
            panel: the population panel.
            variant: the variant a request names; without, the one the panel
                declares, else the default variant of the project.

        Returns:
            The name of the variant.

        Raises:
            ValueError: if the project of the entry has no model variants.
        """
        name = entry.variant_name(
            panel.simulation.variant if variant is None else variant
        )
        if name is None:
            raise ValueError(
                f"The project of the model '{entry.id}' has no model variants."
            )
        return name

    def population_sha256(
        self, entry: ModelEntry, panel: PopulationPanel, variant: str | None = None
    ) -> str:
        """Get the sha256 of the population SBML of a population panel.

        The hash of a request of a population reads it before its answer is
        looked up in the cache of the application (`sbmlsim.serve.app`), so a
        population SBML which was built is answered from what the runner keeps,
        without a model and without a slot of the runner, and a request which
        is answered from the cache costs what the one of a panel costs. One
        which was not built yet is built as `population_model` builds it,
        inside the admission of its model.

        Args:
            entry: the entry of the model, the one the caller holds.
            panel: the population panel.
            variant: the variant of the model, the one the panel declares
                without.

        Returns:
            The sha256 of the text of the population SBML, the
            `model_sha256` of the answer of its run.

        Raises:
            ModelBusy: for a model which has as many requests in the runner
                as it may, when the population SBML is built here.
            ValueError: see `population_model`.
            KeyError: for a variant the project does not have.
        """
        name = self.population_variant(entry, panel, variant)
        built = self._population_models.get(self._population_key(entry, panel, name))
        if built is not None:
            return built[0].sha256
        return self.population_model(entry, panel, variant)[0].sha256

    def _population_key(
        self, entry: ModelEntry, panel: PopulationPanel, variant: str | None
    ) -> str:
        """Get the key the population SBML of a panel is kept under.

        It is the model, the resolved path and the sha256 of the SBML file of
        the variant, the name of the variant and the payload of the panel,
        none of which loads a model.

        Args:
            entry: the entry of the model.
            panel: the population panel.
            variant: the variant of the model, its default variant without.

        Returns:
            The sha256 of the canonical JSON of the key.
        """
        path = entry.project.variant_path(variant).resolve()
        return canonical_json_sha256(
            {
                "model": entry.id,
                "path": str(path),
                "model_sha256": self.sha256(path),
                "variant": entry.variant_name(variant),
                "panel": population_payload(panel),
            }
        )

    def _population_warm(
        self, entry: ModelEntry, panel: PopulationPanel, variant: str | None
    ) -> tuple[PopulationModel, dict[str, tuple[DeliveredUnit, float]], _Warm[str]]:
        """Get the population SBML of a panel, the units of its scalars and its warm model.

        See `population_model`. The population SBML and the units are kept by
        the warm model of the variant, the sha256 of its SBML file and the
        payload of the panel; the warm model of the population SBML is loaded
        under the lock of its key alone and only a model which is ready is
        published, as in `_warm_model`.

        Args:
            entry: the entry of the model.
            panel: the population panel.
            variant: the variant of the model, its default variant without.

        Returns:
            The population SBML, the delivered unit and the factor of every
            scalar and the warm model.
        """
        from sbmlsim.serve.population import population_sbml, scalar_units

        base = self._warm_model(entry, variant)
        name = entry.variant_name(variant)
        key = self._population_key(entry, panel, variant)
        built = self._population_models.get(key)
        if built is None:
            population = population_sbml(base.model.sbml, panel, str(name))
            built = self._population_models.setdefault(
                key, (population, scalar_units(base.model, panel))
            )
        population, units = built
        warm_key = canonical_json_sha256(
            {
                "sha256": population.sha256,
                "simulator": entry.project.simulator.model_dump(mode="json"),
            }
        )
        warm = _kept(
            self._population_warms,
            self._population_loads,
            warm_key,
            lambda: _load(entry, warm_key, population.sbml, population.sha256),
            f"The population SBML '{population.key}' of the model '{entry.id}'",
        )
        return population, units, warm

    def _warm_model(self, entry: ModelEntry, variant: str | None) -> _Warm[_WarmKey]:
        """Get the warm model of a variant of an entry, loaded on its first use.

        A model which is warm is answered without any lock, and a model which
        is not is loaded under the lock of its key alone, so a request for one
        model never waits for the compilation of another; the key is read
        again under that lock, so two threads which ask for one cold model at
        once compile it once and the second one waits for the first. The two
        dictionaries are read and written with the atomic operations of a
        `dict` (`get`, `setdefault` and an assignment of a key), and only a
        model which is ready is published.

        Args:
            entry: the entry of the model.
            variant: the variant of the model, its default variant without.

        Returns:
            The warm model.

        Raises:
            ValueError: if the project of the entry has no model variants.
            KeyError: for a variant the project does not have.
        """
        path = entry.project.variant_path(variant).resolve()
        key: _WarmKey = (entry.id, path)
        return _kept(
            self._warm,
            self._loads,
            key,
            lambda: _load(entry, key, path, self.sha256(path)),
            f"The model '{entry.id}' of '{path}'",
        )


def _kept[K](
    warms: dict[K, _Warm[K]],
    loads: dict[K, threading.Lock],
    key: K,
    load: Callable[[], _Warm[K]],
    what: str,
) -> _Warm[K]:
    """Get a warm model of a runner, loaded on its first use, see `PanelRunner._warm_model`.

    A model which is warm is answered without any lock, and a model which is
    not is loaded under the lock of its key alone, read again under that
    lock, so two threads which ask for one cold model at once load it once;
    only a model which is ready is published, with the atomic operations of
    a `dict`.

    Args:
        warms: the warm models of the runner by their key.
        loads: the lock of the load of every key.
        key: the key of the model.
        load: the load of the model.
        what: the model in the message of its load.

    Returns:
        The warm model.
    """
    warm = warms.get(key)
    if warm is not None:
        return warm
    with loads.setdefault(key, threading.Lock()):
        warm = warms.get(key)
        if warm is None:
            warm = load()
            warms[key] = warm
            logger.info("%s is loaded and stays warm.", what)
        return warm


def _load[K](entry: ModelEntry, key: K, source: Path | str, sha256: str) -> _Warm[K]:
    """Load the model of an entry from an SBML file or text with its simulator.

    The model is loaded in the engine core and the simulator is the serial one
    of the settings of the project, so a project which pins the tolerances of
    its integrator is honoured. The SBML was hashed before it is loaded
    (`PanelRunner.sha256`), so a file which is rewritten during the load gives
    a hash of another model and never the hash of this one to a model of
    another file.

    Args:
        entry: the entry of the model.
        key: the key the model is kept under, see `_Warm`.
        source: the SBML file of the variant, see `PanelRunner._warm_model`,
            or the text of a population SBML.
        sha256: the sha256 of the SBML, see `PanelRunner.sha256`.

    Returns:
        The warm model.
    """
    settings = entry.project.simulator
    simulator = settings.simulator(n_workers=1)
    model = simulator.load(load_model(source))
    return _Warm(key=key, sha256=sha256, model=model, simulator=simulator)


def _run_bytes(run: _Run) -> int:
    """Get the bytes of a run, the measure of the runs a runner keeps.

    Args:
        run: the run.

    Returns:
        The bytes of the arrays of its result, its variables and coordinates,
        which are what grows with its curves, points and times.
    """
    return int(run.result.ds.nbytes)


def _run(
    warm: _Warm[_WarmKey], panel: Panel, scan: Scan, selections: Sequence[str]
) -> ScanResult:
    """Run the scan of a panel on a warm model, which the caller holds the lock of.

    Args:
        warm: the warm model.
        panel: the panel, whose simulation gives the times.
        scan: the scan, see `_scan`.
        selections: the selections the result keeps.

    Returns:
        The result, on its output times (`_run_times`) in the time of the
        result, shifted by the `time_shift` of the panel; a point which did
        not integrate is `NaN` and flagged.
    """
    return warm.simulator.run(
        warm.model,
        scan,
        time=_run_times(panel)[1],
        keep=list(selections),
        on_error="flag",
        progress=False,
    )


def _selections(model: SBMLModel, panel: Panel, panels: Iterable[Panel]) -> list[str]:
    """Get the selections of a run which the panels of a simulation share.

    They are the curves of the panel, in their order, and then the curves of
    every other panel of the variant which shares its simulation, the same
    variant, `end`, `points`, `x_unit`, `preinit` and `derived`, so the panels
    of a page which ask for one state are answered by one run. A curve of
    another panel which the model cannot select is left out, so a panel which
    shares the simulation never fails the run of another one; a curve of the
    panel itself is kept whatever it is, so the panel fails as it fails alone.

    Args:
        model: the warm model the run integrates on.
        panel: the panel of the request.
        panels: the panels of the variant, see
            `sbmlsim.project.Project.panels_of`.

    Returns:
        The selections, each once.
    """
    selections = [curve.id for curve in panel.curves]
    seen = set(selections)
    for other in panels:
        if other.simulation != panel.simulation:
            continue
        for curve in other.curves:
            if curve.id not in seen and model.has_selection(curve.id):
                selections.append(curve.id)
                seen.add(curve.id)
    return selections


def _run_key(
    warm: _Warm[_WarmKey], entry: ModelEntry, panel: Panel, resolved: _Resolved
) -> str:
    """Get the key of a run, of what decides its numbers and not of the panel.

    It is the warm model, which a stored run is read on under its lock, the
    sha256 of its SBML, the engine, the settings of the simulator of the
    project, the times, the steady state and the time shift and the resolved
    scan: the values of the
    pre-initialization and of the dimension of the grid by their target, in
    the canonical order of the targets in which `_scan` gives them to the
    simulator, whatever order the panel declares its knobs in, and the draws
    of its uncertainty, so a run of a band and the run of its curves alone are
    two runs and a request for other draws is one of its own. Every number is
    the exact double (`_exact`), so two states which differ in the last bit
    are two runs. The ids of the knobs and the panel are no part of it: a
    panel whose knobs resolve to the scan of another one is answered by its
    run.

    Args:
        warm: the warm model.
        entry: the entry of the model, whose project gives the settings.
        panel: the panel, whose simulation gives the times.
        resolved: the scan of the request, see `_scan`.

    Returns:
        The sha256 of the canonical JSON of the key, see
        `sbmlsim.hashing.canonical_json_sha256`.
    """
    model_id, path = warm.key
    return canonical_json_sha256(
        {
            "model": model_id,
            "path": str(path),
            "model_sha256": warm.sha256,
            "engine": CORE,
            "simulator": entry.project.simulator.model_dump(mode="json"),
            "start": _exact(panel.simulation.start),
            "end": _exact(panel.simulation.end),
            "points": panel.simulation.points,
            "changes": [
                [
                    [
                        _exact(time),
                        target,
                        value if isinstance(value, str) else _exact(value),
                    ]
                    for time, target, value in point
                ]
                for point in resolved.changes
            ],
            "output": panel.simulation.output,
            "times": [_exact(time) for time in panel.simulation.times],
            "steady_state": (
                None
                if (steady := panel.simulation.steady_state) is None
                else {
                    "absolute_tolerance": _exact(steady.absolute_tolerance),
                    "relative_tolerance": _exact(steady.relative_tolerance),
                    "max_time": _exact(steady.max_time),
                }
            ),
            "time_shift": _exact(panel.simulation.time_shift),
            "seed": panel.simulation.seed,
            "preinit": [[t, _exact(v)] for t, v in resolved.preinit.items()],
            "grid": [[t, _exact(v)] for t, v in resolved.grid.items()],
            "sample": [[t, _exact(v)] for t, v in sorted(resolved.sample.items())],
            "doses": [
                [[t, [_exact(x) for x in times], _exact(d)] for t, times, d in point]
                for point in resolved.doses
            ],
        }
    )


def _exact(value: Any) -> Any:
    """Get a value of a scan as JSON which holds it exactly, see `_run_key`.

    Args:
        value: a number, an array of numbers or a quantity of either, e.g. the
            value of a knob in its unit.

    Returns:
        A number as the hexadecimal text of its double, an array as its shape
        and its numbers, a quantity as its magnitude and its unit, and any
        other value as its type and its representation.
    """
    if isinstance(value, Quantity):
        return {"magnitude": _exact(value.magnitude), "unit": str(value.units)}
    if isinstance(value, np.ndarray):
        numbers = np.asarray(value, dtype=float)
        return {
            "shape": list(numbers.shape),
            "values": [float(number).hex() for number in numbers.ravel()],
        }
    if isinstance(value, (int, float, np.number)):
        return float(value).hex()
    return {"type": type(value).__name__, "repr": repr(value)}


def _scan(
    model: SBMLModel,
    panel: Panel,
    values: Mapping[str, float],
    grid: Mapping[str, GridPoints],
    sample: Mapping[str, Any] | None = None,
) -> _Resolved:
    """Get the scan of a request and the axes of its grid.

    The knobs of the grid span one `Dimension` of the points of their product
    in C order, in the order of the knobs of the panel: the target of every
    such knob and every derived target whose formula reads one of them
    (`sbmlsim.panel.PanelSimulation.derived`) are values of that dimension,
    coupled, so a formula which reads two knobs of the grid has its value at
    every point of the product. A run of the product in one dimension has the
    rows of the product of one dimension per knob, in the same order, which is
    the order of the rows of `PanelResult`. Every other knob is a value of the
    pre-initialization, and so is every derived target whose formula reads no
    knob of the grid.

    A formula is evaluated with numpy over the points of the grid at once, on
    the numbers of the knobs in their declared units, and its value is the
    value of its target in the unit of the model, see `PanelSimulation`.

    The draws of the uncertainty are the last dimension of the scan, so the
    rows of the result are the points of the grid, each with its draws: the
    row of the point `p` and the draw `d` is `p * draws + d`. A draw sets the
    parameters of the model it was drawn for, over the pre-initialization of
    its point and over a value of the grid which sets one of them, since a
    draw is of the fit of that parameter and not of a knob of the panel.

    Every simulation starts from the steady state of the panel
    (`sbmlsim.panel.PanelSimulation.steady_state`), a `SteadyState` of the
    condition of its point, so a knob of the condition equilibrates again,
    and shifts the time of its result by the `time_shift` of the panel.

    Args:
        model: the model, which resolves the units of the knobs.
        panel: the panel.
        values: the value of a knob by its id.
        grid: the points of a knob of the grid by its id.
        sample: the draws of the uncertainty by their target, in the units of
            the model (`_sample`), `None` or empty for a run without a band.

    Returns:
        The scan, of one dimension for a request of a grid and none for one of
        a point, with the dimension of the draws after it for a request of a
        band, the axes of the grid, one per knob of the grid in the order
        of the knobs of the panel, and the values it sets, see `_Resolved`.

    Raises:
        ValueError: if a formula of a derived target is no math of PEtab or
            reads no knob of the panel, and naming the knob, for a knob of the
            grid which sets nothing, which the registry of a service refuses
            when it starts (`_check_derived`).
    """
    preinit: dict[str, Any] = dict(panel.simulation.preinit)
    gridded = [knob for knob in panel.knobs if knob.id in grid]
    axes = tuple(
        GridAxis(
            id=knob.id,
            label=knob.label,
            unit=knob_unit(model, knob),
            values=grid_values(knob, grid[knob.id]),
        )
        for knob in gridded
    )
    # the numbers of every knob of the grid at the points of the product in C
    # order, and the number of every other knob
    mesh = np.meshgrid(*(np.asarray(axis.values) for axis in axes), indexing="ij")
    points = {axis.id: one.ravel() for axis, one in zip(axes, mesh, strict=True)}
    size = math.prod(len(axis.values) for axis in axes)
    numbers = {
        knob.id: float(values.get(knob.id, knob.default))
        for knob in panel.knobs
        if knob.id not in grid
    }
    changed: dict[str, Any] = {}
    for knob in panel.knobs:
        if knob.target is None:
            continue
        if knob.id in points:
            changed[knob.target] = _in_model_units(model, knob, points[knob.id])
        else:
            preinit[knob.target] = _in_model_units(model, knob, numbers[knob.id])
    for target, formula in _formulas(panel).items():
        if points.keys().isdisjoint(formula.symbols):
            preinit[target] = formula.evaluate([numbers[s] for s in formula.symbols])
            continue
        arguments = [
            points[s] if s in points else np.full(size, numbers[s])
            for s in formula.symbols
        ]
        changed[target] = formula.evaluate_array(arguments, size)
    if (
        gridded
        and not changed
        and points.keys().isdisjoint(_dosing_knobs(panel) | _change_knobs(panel))
    ):
        raise ValueError(
            f"The knobs {[knob.id for knob in gridded]} of the grid of the panel "
            f"'{panel.id}' set no target, no derived target, no change and no "
            f"dosing reads them."
        )
    # the changes of every point: the ones of its state of the knobs, the knobs
    # a formula reads at their numbers
    changes = [
        point_changes(
            panel,
            {**numbers, **{knob_id: float(one[i]) for knob_id, one in points.items()}},
        )
        for i in range(size)
    ]
    # the values in the order of their targets and not of the declaration of
    # the knobs, so one state is one scan whichever panel resolves it
    preinit = dict(sorted(preinit.items()))
    changed = dict(sorted(changed.items()))
    dimensions = (
        [Dimension(_GRID_DIMENSION, values=changed)] if gridded and changed else []
    )
    drawn = dict(sample or {})
    draws = [Dimension(UNCERTAINTY_DIMENSION, values=drawn)] if drawn else []
    # the output times are integrated to, so a curve is the solution at its
    # times and not the line between the steps of the integrator around them
    times = _run_times(panel)[0]
    # the steady state every point starts from, of the condition of its point
    steady = panel.simulation.steady_state
    presimulation = None if steady is None else SteadyState(**steady.model_dump())
    doses = _doses(model, panel, numbers, points, size)
    if gridded and (not changed or len(set(doses)) > 1 or len(set(changes)) > 1):
        # the doses or the changes differ by the point: a simulation per point,
        # the values of the grid in its pre-initialization, in C order as the
        # dimension of values has them
        simulations = {
            str(i): Simulation(
                start=panel.simulation.start,
                end=panel.simulation.end,
                preinit_changes={
                    **preinit,
                    **{target: value[i] for target, value in changed.items()},
                },
                changes=[
                    *(_dose_changes(doses[i]) if doses else []),
                    *_panel_changes(changes[i]),
                ],
                presimulation=presimulation,
                times=times,
                time_shift=panel.simulation.time_shift,
                # the seed of the scan, whose point `i` draws from its child
                seed=panel.simulation.seed,
            )
            for i in range(size)
        }
        dimension = Dimension(_GRID_DIMENSION, simulations=simulations)
        simulation = next(iter(simulations.values()))
        return _Resolved(
            scan=Scan(simulation, [dimension, *draws]),
            axes=axes,
            preinit=preinit,
            grid=changed,
            doses=tuple(doses),
            sample=drawn,
            changes=tuple(changes),
        )
    simulation = Simulation(
        start=panel.simulation.start,
        end=panel.simulation.end,
        preinit_changes=preinit,
        changes=[
            *(_dose_changes(doses[0]) if doses else []),
            *_panel_changes(changes[0]),
        ],
        presimulation=presimulation,
        times=times,
        time_shift=panel.simulation.time_shift,
        # the seed of the scan, whose point `i` draws from its child
        seed=panel.simulation.seed,
    )
    return _Resolved(
        scan=Scan(simulation, [*dimensions, *draws]),
        axes=axes,
        preinit=preinit,
        grid=changed,
        doses=tuple(doses[:1]),
        sample=drawn,
        changes=tuple(changes[:1]),
    )


def _doses(
    model: SBMLModel,
    panel: Panel,
    numbers: Mapping[str, float],
    points: Mapping[str, np.ndarray],
    size: int,
) -> list[tuple[tuple[str, tuple[float, ...], float], ...]]:
    """Get the doses of the dosing protocols of a panel after their first one.

    A dose is the value of the knob of the dose in the unit of its target
    (`knob_factor`), added to the target at the times of `dose_times` from
    the interval and the duration of their knobs in the time unit of the model
    (`time_factor`), see `sbmlsim.panel.PanelDosing`.

    Args:
        model: the model, which resolves the units of the knobs.
        panel: the panel.
        numbers: the number of every knob which is not in the grid.
        points: the numbers of every knob of the grid at the points of the
            product in C order.
        size: the points of the grid, 1 for a request of a point.

    Returns:
        Per point the doses of every dosing protocol which gives more than its
        first dose: its target, the times and the increment; empty for a
        panel without a dosing protocol.
    """
    if not panel.simulation.dosing:
        return []
    knobs = {knob.id: knob for knob in panel.knobs}

    def value(knob_id: str, i: int) -> float:
        return float(points[knob_id][i]) if knob_id in points else numbers[knob_id]

    result = []
    for i in range(size):
        point = []
        for dosing in panel.simulation.dosing:
            dose = value(dosing.dose, i) * knob_factor(model, knobs[dosing.dose])
            interval = value(dosing.interval, i) * time_factor(
                model, knobs[dosing.interval]
            )
            duration = (
                None
                if dosing.duration is None
                else value(dosing.duration, i)
                * time_factor(model, knobs[dosing.duration])
            )
            times = dose_times(interval, duration, panel.simulation.end)
            if times:
                point.append((dosing.target, tuple(times), dose))
        result.append(tuple(point))
    return result


def _dose_changes(
    doses: Sequence[tuple[str, tuple[float, ...], float]],
) -> list[Change]:
    """Get the changes of the doses of a point, an increment of its target each.

    A change adds the dose to the target in the state before it, the formula
    `"<target> + <dose>"` with the dose as the exact text of its double, which
    the formula reads back as that double.
    """
    return [
        Change(times=list(times), values={target: f"{target} + {dose!r}"})
        for target, times, dose in doses
    ]


#: a change of a point of a run: its time and its target in the units of the
#: model, and its value, a number or the text of a formula whose knobs are
#: their numbers, see `point_changes`
type PointChange = tuple[float, str, float | str]

#: an identifier of the math of PEtab outside of the brackets of a
#: concentration and of a name with a dot, where a knob is read
_IDENTIFIER: Final = r"(?<![A-Za-z0-9_.\[]){}(?![A-Za-z0-9_\]])"


def point_changes(panel: Panel, state: Mapping[str, float]) -> tuple[PointChange, ...]:
    """Get the changes a state of the knobs of a panel runs, in their order.

    They are the changes of the simulation (`sbmlsim.panel.PanelChange`)
    which belong to the state (`PanelChange.applies`): a number as it is, a
    formula with every knob it reads replaced by the number the knob carries
    in its declared unit, in parentheses and as the exact text of its double
    (`repr`), which the math of PEtab reads back as that double, so the
    formula sees the knob as a derived target does. The other symbols of a
    formula are selections of the model, which sbmlsim evaluates with the
    state just before the change.

    Args:
        panel: the panel.
        state: the number of every knob by its id.

    Returns:
        The changes, see `PointChange`.
    """
    knobs = {knob.id for knob in panel.knobs}
    changes: list[PointChange] = []
    for change in panel.simulation.changes:
        if not change.applies(state):
            continue
        if change.value is not None:
            changes.append((float(change.time), change.target, float(change.value)))
            continue
        # a change of no value is one of a formula, `PanelChange._check_value`
        formula = str(change.formula)
        for knob in sorted(_formula_symbols(formula) & knobs):
            formula = re.sub(
                _IDENTIFIER.format(re.escape(knob)),
                f"({float(state[knob])!r})",
                formula,
            )
        changes.append((float(change.time), change.target, formula))
    return tuple(changes)


def _panel_changes(changes: Sequence[PointChange]) -> list[Change]:
    """Get the timed changes of a point of a panel, one change per time.

    Args:
        changes: the changes of the point, see `point_changes`.

    Returns:
        The changes, in the order of their times, every value a number in the
        unit of its target in the model or a formula, which sbmlsim evaluates
        with the state just before its change, the values of one time
        together (PEtab v2).
    """
    timed: dict[float, dict[str, float | str]] = {}
    for time, target, value in changes:
        timed.setdefault(time, {})[target] = value
    return [Change(times=time, values=values) for time, values in sorted(timed.items())]


def _formulas(panel: Panel, where: str = "") -> dict[str, CompiledFormula]:
    """Compile the formulas of the derived targets of a panel.

    Args:
        panel: the panel.
        where: the model and the variant of the panel, which a problem names
            after the panel, e.g. ` of the model 'hctz' in its variant
            'default'`; empty for a run, which names the panel alone.

    Returns:
        The compiled formula of every derived target, by the target, in the
        order the panel declares them.

    Raises:
        ValueError: naming the panel, the target and the formula, for a
            formula which is no math of PEtab; naming the panel, the target
            and the symbols, for a formula which reads a symbol which is no
            knob of the panel.
    """
    knobs = sorted(knob.id for knob in panel.knobs)
    formulas: dict[str, CompiledFormula] = {}
    for target, formula in panel.simulation.derived.items():
        try:
            compiled = compile_formula(formula)
        except ValueError as error:
            raise ValueError(
                f"The formula '{formula}' of the derived target '{target}' of the "
                f"panel '{panel.id}'{where} is no math of PEtab: {error}"
            ) from error
        unknown = sorted(set(compiled.symbols).difference(knobs))
        if unknown:
            raise ValueError(
                f"The formula '{formula}' of the derived target '{target}' of the "
                f"panel '{panel.id}'{where} reads {unknown}, which are no knobs of "
                f"the panel; a formula reads the knobs of its panel, which are "
                f"{knobs}."
            )
        formulas[target] = compiled
    return formulas


def _panel_units(model: SBMLModel, panel: Panel) -> PanelUnits:
    """Resolve the units a panel declares in the registry of its model.

    Args:
        model: the model of the panel.
        panel: the panel.

    Returns:
        The units, see `PanelUnits`.

    Raises:
        ValueError: naming both units, for an `x_unit` which is no time unit
            of the model, see `_x_unit`, or for a unit of a curve which is no
            unit of its values, see `curve_unit`; naming the series and its
            unit, for a unit of a series which is no unit, see `_series_unit`;
            naming the panel, for limits of its axes which are no limits of
            the units it is delivered in, see `_check_limits`.
    """
    _check_limits(model, panel)
    _, series = panel_curve_units(model, panel)
    return PanelUnits(x=_x_unit(model, panel), series=series)


def panel_curve_units(
    model: SBMLModel, panel: Panel
) -> tuple[dict[str, DeliveredUnit], dict[str, DeliveredUnit | None]]:
    """Get the units the curves and the series of a panel are delivered in.

    They are the units of `curve_unit` and `_series_unit` with one text per
    unit within the panel: every unit which is one unit (`_same_unit`) with a
    unit the panel declares takes the text of the first such declaration, in
    the order of the curves and then of the series, and a unit no declaration
    is keeps the text the model gives it. So a curve declared `mM` and a curve
    of the same unit which declares none are both `mM`, and `mM` and `mmol/l`
    declared on two curves are both `mM`: a renderer which groups the units of
    a panel by their text, on one axis or under one colour bar of the
    readouts of a map, whose run is a panel (`sbmlsim.panel.MapPanel.run_panel`),
    groups them as units. The units themselves are the ones of every curve and
    series, which convert their values as before.

    Args:
        model: the model of the panel, whose unit ids the units may name.
        panel: the panel.

    Returns:
        The units of the curves by the id of a curve, and the units of the
        series by the id of a series, see `PanelUnits.series`.

    Raises:
        ValueError: naming both units, for a unit of a curve which is no unit
            of its values, see `curve_unit`; naming the series and its unit,
            for a unit of a series which is no unit, see `_series_unit`.
    """
    curves = {curve.id: curve_unit(model, curve) for curve in panel.curves}
    series = {data.id: _series_unit(model, panel, data) for data in panel.data}
    declared = [curves[curve.id] for curve in panel.curves if curve.unit] + [
        unit for data in panel.data if data.unit and (unit := series[data.id])
    ]

    def uniform(unit: DeliveredUnit) -> DeliveredUnit:
        """Get the unit with the text of the first declaration of it."""
        if unit.unit is None:
            return unit
        first = next((one for one in declared if _same_unit(one, unit)), None)
        return unit if first is None else replace(unit, text=first.text)

    return (
        {key: uniform(unit) for key, unit in curves.items()},
        {key: None if unit is None else uniform(unit) for key, unit in series.items()},
    )


def _limited(panel: Panel) -> bool:
    """Tell whether a panel declares limits or bands of its axes, `_check_limits`."""
    return (
        panel.y_min is not None
        or panel.y_max is not None
        or panel.x_max is not None
        or bool(panel.bands)
    )


def check_seed(model: SBMLModel, panel: Panel | PopulationPanel) -> None:
    """Check that a panel of a model with draws of distrib declares their seed.

    Args:
        model: the model the panel runs on.
        panel: the panel, or a population panel.

    Raises:
        SeedError: naming the panel and the draws, for a model with draws and
            a panel without a seed.
    """
    if model.draws and panel.simulation.seed is None:
        raise SeedError(
            f"The panel '{panel.id}' runs a model which draws "
            f"{', '.join(model.draws)} of distrib in its initial assignments, "
            f"which every simulation draws from its seed: the panel declares "
            f"no seed, give it one, `PanelSimulation(seed=...)` or the "
            f"attribute `seed` of its `simulation`."
        )


def _check_limits(model: SBMLModel, panel: Panel) -> None:
    """Check the limits of the axes of a panel against the units it is delivered in.

    A limit of the value axis (`Panel.y_min`, `Panel.y_max`) and an end of
    a reference band (`Panel.bands`) is a number in the unit the curves of
    the panel are delivered in (`curve_unit`), which is therefore one unit:
    curves of different units share no axis a number could be a limit or a
    band of. The `x_max` is a number in the unit the x is delivered in
    (`_x_unit`) and lies within the simulation, whose `end` is in the time
    unit of the model and whose time the x delivers shifted by its
    `time_shift`, so the axis ends at `end + time_shift`. Both are checked
    when the service starts (`_check_derived`) and where the units of a
    panel are resolved, for a run of the panel and for its study data alike,
    see `_panel_units`.

    Args:
        model: the model of the panel, whose unit ids the units may name.
        panel: the panel.

    Raises:
        ValueError: naming the panel and the curves with their units, for y
            limits or bands of curves which are delivered in different units;
            naming the panel, the `x_max`, the end and its unit, for an `x_max` past
            the end of the simulation; naming both units, for a unit of a
            curve or an `x_unit` which is no unit of its values, see
            `curve_unit` and `_x_unit`.
    """
    if panel.y_min is not None or panel.y_max is not None or panel.bands:
        delivered = [(curve.id, curve_unit(model, curve)) for curve in panel.curves]
        first = delivered[0][1]
        if not all(_same_unit(first, unit) for _, unit in delivered):
            named = ", ".join(
                f"the curve '{curve_id}' in "
                + (f"'{unit.text}'" if unit.text else "no unit")
                for curve_id, unit in delivered
            )
            limited = panel.y_min is not None or panel.y_max is not None
            if not panel.bands:
                what = "limits of the value axis"
            elif limited:
                what = "limits and the bands of the value axis"
            else:
                what = "bands"
            raise ValueError(
                f"The {what} of the panel '{panel.id}' are in the unit its curves "
                f"are delivered in, which they do not share: {named}."
            )
    if panel.x_max is not None:
        x_unit = _x_unit(model, panel)
        end = panel.simulation.end + panel.simulation.time_shift
        if x_unit.unit is not None:
            end = float(
                model.Q(end, time_unit(model) or "dimensionless").to(x_unit.unit).m
            )
        if panel.x_max > end and not math.isclose(panel.x_max, end, rel_tol=1e-12):
            unit = f" '{x_unit.text}'" if x_unit.text else " no unit"
            raise ValueError(
                f"The x_max={panel.x_max} of the panel '{panel.id}' lies beyond the "
                f"end of its simulation, which is {end} in{unit}, the unit of its "
                f"x, with the shift of its time."
            )


def _same_unit(one: DeliveredUnit, other: DeliveredUnit) -> bool:
    """Tell whether two delivered units are one unit, whatever their texts.

    A unit is compared by what it is and not by how it is written: `uM` and
    `umol/l` are one unit, which pint does not tell by the equality of its
    units, so a value of one is converted into the other.

    Args:
        one: a unit.
        other: another unit.

    Returns:
        Whether a value in `one` is the same value in `other`; values without
        a unit (`UNITLESS`) are one unit with each other and with no other.
    """
    if one.unit is None or other.unit is None:
        return one.unit is None and other.unit is None
    try:
        factor = float((1.0 * one.unit).to(other.unit).m)
    except _UNIT_ERRORS:
        return False
    return math.isclose(factor, 1.0, rel_tol=1e-12)


def _resolved(
    model: SBMLModel, text: str, what: str, *, declared: bool = False
) -> DeliveredUnit:
    """Resolve a unit of a panel or of its model, see `DeliveredUnit`.

    It is the one place a unit of a panel is read: in the registry of the
    model, whose unit ids a declaration may name (`SBMLModel.Q`) and whose own
    units are expressions of pint, so the x and the curves of a run and the
    study data under them are converted with one unit and report one text.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        text: the unit, empty for values which carry none.
        what: the declaration the unit belongs to, which a problem names, e.g.
            `the curve 'Cve_hctz'`.
        declared: whether the unit is declared by the panel, whose text is
            then named as it is declared (`declared_unit`), else the unit the
            model gives the values (`shown_unit`).

    Returns:
        The text and that unit, `UNITLESS` for an empty text.

    Raises:
        ValueError: naming the unit and `what`, for a text which is no unit of
            pint and no unit of the model.
    """
    if not text:
        return UNITLESS
    try:
        unit = model.Q(1.0, text).units
    except _UNIT_ERRORS as err:
        raise ValueError(
            f"The unit '{text}' of {what} is no unit of pint and no unit of the "
            f"model: {err}"
        ) from err
    shown = declared_unit(unit, text) if declared else shown_unit(unit, text)
    return DeliveredUnit(text=shown, unit=unit)


def _in_order(
    items: Iterable[tuple[str, Any, str]], registry: Any, /
) -> Iterable[tuple[str, Any, str]]:
    """Keep the factors of a unit in their order, a sort of `pint` which sorts none."""
    return items


def declared_unit(unit: PlainUnit, text: str) -> str:
    """Get the text a result names a unit a panel declares with.

    The text is the declaration in the short form of pint, in the order it is
    declared: `mM` stays `mM`, `uM` is `μM` and `umol/min/g` is `μmol/min/g`.
    It is so whether or not the values of the model are converted into it,
    also for a unit id of the model of the same name (`mM`, which a model
    defines as `mmol/l`). A unit which pint has no symbol for keeps its
    declaration (`%`). The declaration is named so only where pint reads it
    as the resolved unit; a unit id of the model alone, e.g. `mmole_per_l`, and
    a unit id which is another unit than the one of pint of its name are the
    short form of their expression (`shown_unit`). Within a panel the first
    declaration of a unit names it, see `panel_curve_units`.

    Args:
        unit: the resolved unit, in the registry of the model.
        text: the unit as the panel declares it.

    Returns:
        The short form of the declaration in its order, else `shown_unit`.
    """
    formatter = package_ureg.formatter
    try:
        own = package_ureg.Unit(text)
        factor = float((1.0 * own).to(unit).m)
        short = formatter.format_unit(own, "~P", sort_func=_in_order)
        long = formatter.format_unit(own, "P", sort_func=_in_order)
    except _UNIT_ERRORS:
        return shown_unit(unit, text)
    if not short or not math.isclose(factor, 1.0, rel_tol=1e-12):
        return shown_unit(unit, text)
    # a unit without a symbol of pint, e.g. the `percent` of sbmlsim, keeps the
    # text of its declaration, `%`
    return text.strip() if short == long else short


def shown_unit(unit: PlainUnit, text: str) -> str:
    """Get the text a result names a unit with: the short form of pint.

    It is the form the axes of the figures of sbmlsim name a unit in
    (`sbmlsim.plot.resolve`), the name of a unit the model gives: `hr` is `h`,
    `uM` and `µM` are `μM`, a unit id of a model is its expression
    (`mg_per_min` is `mg/min`), the factors sorted by pint. A unit a panel
    declares is named by its declaration instead (`declared_unit`), which a
    figure of an experiment does not keep, so the two may name one declared
    unit differently, e.g. `mg/min/kg` of a panel and `mg/kg/min` of a figure.

    Args:
        unit: the resolved unit.
        text: the unit as it is declared or as the model gives it.

    Returns:
        The text of the unit of `sbmlsim.units.short_unit` (the name the SBML
        gives a unit definition whose factor is no prefix, else its
        expression), `text` where it has none, i.e. for a dimensionless unit,
        whose short form is empty, and for one pint does not format.
    """
    return short_unit(unit) or text


def _checked(
    model: SBMLModel, declared: str, model_text: str, what: str
) -> DeliveredUnit:
    """Resolve a declared unit of a panel and check it against its values.

    It is the one check of a declaration: of the `x_unit` against the time
    unit of the model (`_x_unit`) and of the unit of a curve against the unit
    the model gives its selection (`curve_unit`). A declaration which does
    not convert is therefore refused where the units of a panel are resolved,
    the same way for a run of the panel, which converts the values, and for
    its study data, which only asks for the units.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        declared: the declared unit, which is not empty.
        model_text: the unit the model gives the values, empty for values
            which carry none.
        what: the declaration the unit belongs to, which a problem names, e.g.
            `the curve 'Cve_hctz'`.

    Returns:
        The declared unit, see `DeliveredUnit`.

    Raises:
        ValueError: naming the declared unit and the unit of the model, for a
            declaration which is no unit at all and for one the values of the
            model do not convert to.
    """
    try:
        delivered = _resolved(model, declared, what, declared=True)
        model.Q(1.0, model_text or "dimensionless").to(delivered.unit)
    except _UNIT_ERRORS as err:
        gives = f"in '{model_text}'" if model_text else "no unit"
        raise ValueError(
            f"The unit '{declared}' of {what} is no unit of its values, which "
            f"the model gives {gives}."
        ) from err
    return delivered


def _x_unit(model: SBMLModel, panel: Panel) -> DeliveredUnit:
    """Get the unit the x of a panel is delivered in, see `PanelUnits`.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        panel: the panel.

    Returns:
        The `x_unit` the panel declares, else the time unit of the model,
        `UNITLESS` for a model whose time has no unit and a panel which
        declares none, whose times are delivered as they are.

    Raises:
        ValueError: naming the declared unit and the time unit of the model,
            for an `x_unit` which is no unit at all or no time of the model.
    """
    model_unit = time_unit(model)
    declared = panel.simulation.x_unit
    if not declared:
        return _resolved(model, model_unit, "the time of the model")
    return _checked(model, declared, model_unit, "the x of the panel")


def curve_unit(model: SBMLModel, curve: PanelCurve) -> DeliveredUnit:
    """Get the unit a curve of a panel is delivered in, see `PanelUnits`.

    It is the unit the curve declares, else the unit the model gives its
    selection: the one rule of the curves of a run (`_result`) and of the
    study data under them (`sbmlsim.serve.data`), so the points of a series
    are drawn in the unit of its curve.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        curve: the curve, one of `Panel.curves`.

    A declared unit is checked against the unit the model gives the
    selection (`_checked`), so a curve which declares a unit its values do not
    convert to is refused where the units are resolved and not only where a
    run converts them.

    Returns:
        The unit, `UNITLESS` for a curve which declares none and whose
        selection the model gives none either.

    Raises:
        ValueError: naming both units, for a declared unit which is no unit at
            all or which the values of the model do not convert to.
    """
    model_text = model.uinfo.get(curve.id, "") or ""
    what = f"the curve '{curve.id}'"
    if curve.conversion is not None:
        # the unit of converted values is reported as it is declared, see
        # `sbmlsim.panel.LinearConversion`, e.g. `%`, and the unit they convert
        # from is checked
        value_unit(model, curve)
        return _resolved(model, curve.unit or "", what, declared=True)
    if not curve.unit:
        return _resolved(model, model_text, what)
    return _checked(model, curve.unit, model_text, what)


def value_unit(model: SBMLModel, curve: PanelCurve) -> DeliveredUnit:
    """Get the unit the values of a curve are converted into by their unit.

    It is the unit of the curve (`curve_unit`), and for a curve of a linear
    conversion the unit the conversion converts from, its `unit`, else the
    one the model gives the selection, checked as the unit of a curve is.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        curve: the curve, one of `Panel.curves`.

    Returns:
        The unit, `UNITLESS` for values which carry none.

    Raises:
        ValueError: naming both units, for a unit which is no unit at all or
            which the values of the model do not convert to.
    """
    if curve.conversion is None:
        return curve_unit(model, curve)
    model_text = model.uinfo.get(curve.id, "") or ""
    what = f"the curve '{curve.id}'"
    if not curve.conversion.unit:
        return _resolved(model, model_text, what)
    return _checked(model, curve.conversion.unit, model_text, what)


def _series_unit(
    model: SBMLModel, panel: Panel, data: PanelData
) -> DeliveredUnit | None:
    """Get the unit a series of the study data of a panel is delivered in.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        panel: the panel of the series.
        data: the declaration of the series, one of `Panel.data`.

    The unit a series declares itself is delivered as it is, it is not
    checked against the unit of its curve (`sbmlsim.panel.PanelData.unit`),
    while the unit of the curve is the checked one of `curve_unit`, so one
    rule holds for a curve and the series under it.

    Returns:
        The unit the series declares itself, else the unit of the curve it
        belongs under (`curve_unit`, the unit of the model for a curve which
        declares none), `None` for a series whose own `id` is no curve of the
        panel, which is delivered in the unit of its own dataset.

    Raises:
        ValueError: naming the series and the unit, for a unit of the series
            which is no unit of pint and none of the model; naming both units,
            for a unit of its curve which is no unit of its values.
    """
    if data.unit:
        return _resolved(model, data.unit, f"the series '{data.id}'", declared=True)
    curve = panel.curve_of(data)
    return None if curve is None else curve_unit(model, curve)


def time_unit(model: SBMLModel) -> str:
    """Get the time unit of a model, the unit the time of a result is in.

    It is the unit the scan core puts into `ScanResult.units[TIME]`, read
    from the same place, so the x of a result and the x of its study data are
    the same unit, see `PanelRunner.units`.

    Args:
        model: the model.

    Returns:
        The unit, empty for a model whose time has no unit. An SBML without
        time units has the `second` the units of a model fall back to
        (`sbmlsim.units.UnitsInformation.from_sbml`), so the empty text is the
        time of a `UnitsInformation` which carries none.
    """
    return model.uinfo.get(TIME, "") or ""


def knob_unit(model: SBMLModel, knob: Knob) -> str | None:
    """Get the unit of the values of a knob, the one of its target without one.

    It is the unit of the `GridAxis` of a knob of the grid of a run.

    Args:
        model: the model of the knob.
        knob: the knob.

    Returns:
        The unit the knob declares, else the unit of its target in the model,
        `None` for a target which has none and for a knob without a target
        which declares none.
    """
    if knob.unit is not None or knob.target is None:
        return knob.unit
    unit: str | None = model.uinfo.get(knob.target)
    return unit


def _in_model_units(model: SBMLModel, knob: Knob, value: Any) -> Any:
    """Get a value or an array of values of a knob in the units of the model.

    A knob which declares its unit gives a quantity, which the simulation
    converts into the unit of the target; a knob without one gives the value
    as it is, i.e. in the unit of its target. A knob in a unit with an offset,
    e.g. a temperature in °C, gives the number in the unit of its target,
    `value * factor + offset` of `knob_conversion`, which the recipe of a
    bundle computes alike, since the conversion of a quantity knows no
    reading on the scale of a target (37 °C into the `delta_degC` of a
    temperature is a reading of 37 and no 310.15 K).

    Args:
        model: the model of the knob, whose unit ids the unit may name.
        knob: the knob.
        value: the value or the array of the values.

    Returns:
        The quantity or the value.

    Raises:
        ValueError: see `knob_conversion`, for a knob whose unit has an offset
            and does not convert into the unit of its target unambiguously, or
            whose unit is an absolute temperature and its target a reading.
    """
    if knob.unit is None:
        return value
    if knob.target is not None and _temperature_knob(model.uinfo, knob.unit):
        factor, offset = knob_conversion(model, knob)
        if _has_offset(model.uinfo, knob.unit):
            if np.ndim(value) == 0:
                return float(value) * factor + offset
            return np.asarray(value, dtype=float) * factor + offset
    return model.Q(value, knob.unit)


def knob_factor(model: SBMLModel, knob: Knob) -> float:
    """Get the factor from the unit of a knob to the unit of its target in the model.

    A value `v` of the knob is `v * factor` in the unit of its target, which
    is what the simulation of `_in_model_units` sets, the quantity converted
    into the unit of the target as `sbmlsim.units.UnitsInformation` does it
    with every change (`normalize_changes`).

    Args:
        model: the model of the knob, whose unit ids the unit may name.
        knob: the knob, which has a target.

    Returns:
        The factor, 1 for a knob which declares no unit, whose values are in
        the unit of its target.

    Raises:
        ValueError: naming the knob, for a knob without a target, for a unit
            which does not convert into the unit of its target and for a
            conversion which is no factor, a unit with an offset.
    """
    if knob.target is None:
        raise ValueError(f"The knob '{knob.id}' has no target, so it has no factor.")
    if knob.unit is None:
        return 1.0
    target = model.uinfo.get(knob.target) or "dimensionless"
    return _factor(model, knob.unit, target, f"the knob '{knob.id}'")


def knob_conversion(model: SBMLModel, knob: Knob) -> tuple[float, float]:
    """Get the conversion from the unit of a knob to the unit of its target.

    A value `v` of the knob is `v * factor + offset` in the unit of its
    target. A knob in a unit without an offset converts by its factor alone
    (`knob_factor`, the offset is 0). A knob in a unit with an offset, a
    temperature in °C or °F, which a reader reads and sets, converts as its
    target holds a temperature:

    - a target declared in a unit whose id names a scale with an offset,
      `delta_degC` as pint names its step or `degC` itself, and which the
      model defines as a step of that scale (a kelvin, as SBML has no unit
      with an offset), holds the reading on that scale, the degrees Celsius
      above 0 °C: 37 °C is 37, and 98.6 °F is 37 as well (`_reading_scale`);
    - any other temperature, e.g. `kelvin`, is absolute: 37 °C is 310.15.

    A pairing whose meaning is ambiguous is refused: a target declared in a
    unit whose id names a scale and whose definition is no step of it, e.g.
    a `degF` defined as a kelvin, and a knob in an absolute temperature, e.g.
    `K`, of a target which holds a reading, since a kelvin of pint is a
    temperature and a step alike.

    Args:
        model: the model of the knob, whose unit ids the unit may name.
        knob: the knob, which has a target.

    Returns:
        The factor and the offset, `(1.0, 0.0)` for a knob which declares no
        unit, whose values are in the unit of its target.

    Raises:
        ValueError: naming the knob, for a knob without a target, for a unit
            which does not convert into the unit of its target and for a
            pairing whose meaning is ambiguous, see above.
    """
    return _conversion(model.uinfo, knob)


def _conversion(units: UnitsInformation, knob: Knob) -> tuple[float, float]:
    """Get the conversion of `knob_conversion` from the units of a model.

    Args:
        units: the units of the model, whose unit ids the unit may name.
        knob: the knob, which has a target.

    Returns:
        The factor and the offset, see `knob_conversion`.

    Raises:
        ValueError: see `knob_conversion`.
    """
    if knob.target is None:
        raise ValueError(f"The knob '{knob.id}' has no target, so it has no factor.")
    if knob.unit is None:
        return 1.0, 0.0
    what = f"the knob '{knob.id}'"
    target = units.get(knob.target) or "dimensionless"
    if not _temperature_knob(units, knob.unit):
        return _unit_factor(units, knob.unit, target, what), 0.0
    declared = units.declared.get(knob.target, "")
    scale = _reading_scale(units, declared, target, f"{what} sets '{knob.target}'")
    offset_unit = _has_offset(units, knob.unit)
    if scale is None:
        if not offset_unit and not _has_offset(units, target):
            return _unit_factor(units, knob.unit, target, what), 0.0
        # a knob or a target in a unit with an offset, e.g. the temperature
        # in degrees Celsius of the unit kind celsius of SBML Level 2 Version
        # 1, whose number is the temperature on that scale: 310.15 K is 37
        return _affine(units, knob.unit, target, what)
    if not offset_unit and not _is_step(units, knob.unit):
        raise ValueError(
            f"The unit '{knob.unit}' of {what} is an absolute temperature or a "
            f"step of one, and its target '{knob.target}' holds a reading on the "
            f"scale of '{_symbol(units, scale)}' (its unit '{declared}'), so the "
            f"meaning of a value is ambiguous: declare the knob in "
            f"'{_symbol(units, scale)}' for a reading or in "
            f"'{_symbol(units, 'delta_' + scale)}' for a step."
        )
    if not offset_unit:
        return _unit_factor(units, knob.unit, target, what), 0.0
    return _affine(units, knob.unit, scale, what)


def _symbol(units: UnitsInformation, name: str) -> str:
    """Get the symbol of a unit of the registry of a model, e.g. `degC` of `degree_Celsius`."""
    symbol: str = units.ureg.get_symbol(name)
    return symbol


def _temperature_knob(units: UnitsInformation, unit: str) -> bool:
    """Check whether a unit of a knob is a temperature, with an offset or without.

    Args:
        units: the units of the model, whose unit ids the unit may name.
        unit: the unit.

    Returns:
        Whether it is a temperature; a unit which cannot be read is none, which
        the conversion of its factor refuses with its error.
    """
    try:
        dimensionality = units.quantity(1.0, unit).dimensionality
    except _UNIT_ERRORS:
        return False
    return bool(dimensionality == {"[temperature]": 1})


def _has_offset(units: UnitsInformation, unit: str) -> bool:
    """Check whether a unit has an offset, e.g. °C, which a factor cannot convert.

    Args:
        units: the units of the model, whose unit ids the unit may name.
        unit: the unit.

    Returns:
        Whether a quantity of the unit is no multiple of its base unit.
    """
    try:
        return not units.quantity(1.0, unit)._is_multiplicative
    except _UNIT_ERRORS:
        return False


def _step_of(units: UnitsInformation, quantity: Quantity) -> str | None:
    """Get the unit with an offset a quantity is a step of, e.g. `delta_degC` of `degC`.

    Args:
        units: the units of the model, whose registry the quantity is of.
        quantity: a quantity of one of its unit.

    Returns:
        The name of the unit with an offset in the registry of the quantity,
        e.g. `degree_Celsius`, for a unit which is a step of pint (`delta_` and
        the name of a unit with an offset), `None` for any other unit.
    """
    items = list(quantity.unit_items())
    if len(items) != 1 or items[0][1] != 1 or not items[0][0].startswith("delta_"):
        return None
    name = items[0][0].removeprefix("delta_")
    return name if name in units.ureg else None


def _is_step(units: UnitsInformation, unit: str) -> bool:
    """Check whether a unit of a knob is a step of a temperature, e.g. `Δ°C`.

    Args:
        units: the units of the model, whose unit ids the unit may name.
        unit: the unit.

    Returns:
        Whether it is a step of pint, see `_step_of`.
    """
    try:
        return _step_of(units, units.quantity(1.0, unit)) is not None
    except _UNIT_ERRORS:
        return False


def _reading_scale(
    units: UnitsInformation, declared: str, target: str, what: str
) -> str | None:
    """Get the scale a temperature of the model is a reading on, from its unit id.

    SBML has no unit with an offset (but the unit kind celsius of Level 2
    Version 1, an absolute temperature on its scale and no reading, for which
    this gives `None`), so a model which holds a temperature as
    its degrees Celsius declares it in a step of a kelvin, a unit definition
    of the kind kelvin without an offset, whose id says what its number is:

    - a step as pint names it, `delta_degC`: the number is the reading on the
      Celsius scale, the temperature above 0 °C;
    - the unit with the offset itself, `degC` (or `celsius`, `°C`): the model
      names the scale of its number and SBML cannot define the offset, so the
      number is the reading on that scale as well; an absolute temperature
      would name no scale of an offset.

    In either case the definition of the model is the size of a step of that
    scale (a kelvin for °C, five ninths of one for °F), so a number of the
    model is a number of degrees of the scale.

    Args:
        units: the units of the model.
        declared: the unit id the target declares, empty for none.
        target: the expression of the unit of the target, e.g. `kelvin`.
        what: the knob and its target, which a problem names.

    Returns:
        The unit of pint whose scale the target is a reading on, e.g.
        `degree_Celsius` for `delta_degC` and `degC`, `None` for a target
        which holds an absolute temperature (or no temperature, which its
        conversion refuses).

    Raises:
        ValueError: naming `what`, the unit, its definition and what to
            declare, for a unit id of a scale whose definition in the model is
            not the size of a step of that scale, e.g. a `degF` defined as a
            kelvin, which is no degree Fahrenheit and no reading of one.
    """
    ureg = units.ureg
    if declared == "" or declared not in ureg:
        return None
    try:
        own = ureg.Quantity(1.0, declared)
    except _UNIT_ERRORS:
        return None
    if own.dimensionality != {"[temperature]": 1}:
        return None
    if _has_offset(units, target):
        # the model defines the unit with its offset, the unit kind celsius of
        # SBML Level 2 Version 1: an absolute temperature on its scale, which
        # converts with that offset, and no reading in a step of it
        return None
    if own._is_multiplicative:
        scale = _step_of(units, own)
        step = own
    else:
        (scale, _), *_ = own.unit_items()
        step = ureg.Quantity(1.0, f"delta_{scale}")
    if scale is None:
        return None
    if not _same_size(step, units.quantity(1.0, target)):
        raise ValueError(
            f"{what[0].upper()}{what[1:]}, whose unit '{declared}' names the scale "
            f"of '{_symbol(units, scale)}' and is defined as '{target}' in the "
            f"model, which is no step of that scale, so the meaning of a value "
            f"is ambiguous: define the unit as a step of the scale (a "
            f"'{_symbol(units, 'delta_' + scale)}') for a reading on it, or name it "
            f"'{target}' for an absolute temperature."
        )
    return scale


def _same_size(one: Quantity, other: Quantity) -> bool:
    """Check whether two quantities of one unit each are the same unit, by their factors."""
    one = one.to_base_units()
    other = other.to_base_units()
    return one.dimensionality == other.dimensionality and math.isclose(
        float(one.magnitude), float(other.magnitude), rel_tol=1e-12, abs_tol=0.0
    )


def _affine(
    units: UnitsInformation, source: str, target: str, what: str
) -> tuple[float, float]:
    """Get the factor and the offset which convert a value of one unit into another.

    Args:
        units: the units of the model, whose unit ids the units may name.
        source: the unit of the values, with an offset or without.
        target: the unit they are converted into.
        what: the declaration the units belong to, which a problem names.

    Returns:
        The factor and the offset: `v` of the source is `v * factor + offset`
        of the target.

    Raises:
        ValueError: naming `what` and both units, for units which do not
            convert.
    """
    try:
        # the factor is the one of the step of the source unit, e.g. 5/9 of a
        # °F into a kelvin, and not the difference of two converted values
        step = units.ureg.Quantity(1.0, _step_unit(units, source))
        factor = float(step.to(_step_unit(units, target)).m)
        offset = float(units.quantity(0.0, source).to(target).m)
    except _UNIT_ERRORS as err:
        raise ValueError(
            f"The unit '{source}' of {what} does not convert into '{target}': {err}"
        ) from err
    return factor, offset


def _step_unit(units: UnitsInformation, unit: str) -> Any:
    """Get the unit a step converts into: the step of a unit with an offset, else the unit."""
    quantity = units.quantity(1.0, unit)
    (name, _), *_ = quantity.unit_items()
    if not quantity._is_multiplicative:
        return units.ureg.Unit(f"delta_{name}")
    return quantity.units


def time_factor(model: SBMLModel, knob: Knob) -> float:
    """Get the factor from the unit of a knob of a time to the time unit of the model.

    A knob of the interval or of the duration of a dosing protocol has no
    target; a value `v` of it is `v * factor` in the time unit of the model.

    Args:
        model: the model of the knob, whose unit ids the unit may name.
        knob: the knob.

    Returns:
        The factor, 1 for a knob which declares no unit, whose values are in
        the time unit of the model.

    Raises:
        ValueError: naming the knob, for a unit which is no time.
    """
    if knob.unit is None:
        return 1.0
    return _factor(model, knob.unit, time_unit(model), f"the knob '{knob.id}'")


def curve_factor(model: SBMLModel, curve: PanelCurve) -> float:
    """Get the factor from the unit the model gives a curve to its delivered unit.

    A value of the selection of the curve in the unit of the model times the
    factor is the value in the unit the curve is delivered in (`curve_unit`),
    which a run of the panel converts its values to (`_result`); for a curve of
    a linear conversion it is the value in the unit the conversion converts
    from (`value_unit`), which the conversion then maps.

    Args:
        model: the model of the curve, whose unit ids the unit may name.
        curve: the curve, one of `Panel.curves`.

    Returns:
        The factor, 1 for values which carry no unit.

    Raises:
        ValueError: naming both units, for a unit of the curve which is no
            unit of its values, see `curve_unit`, and naming the curve, for
            a conversion which is no factor, a unit with an offset.
    """
    delivered = value_unit(model, curve)
    if delivered.unit is None:
        return 1.0
    model_text = model.uinfo.get(curve.id, "") or "dimensionless"
    return _factor(model, model_text, delivered.unit, f"the curve '{curve.id}'")


def _factor(model: SBMLModel, source: str, target: str | PlainUnit, what: str) -> float:
    """Get the factor which converts a value of one unit into another, see `_unit_factor`."""
    return _unit_factor(model.uinfo, source, target, what)


def _unit_factor(
    units: UnitsInformation, source: str, target: str | PlainUnit, what: str
) -> float:
    """Get the factor which converts a value of one unit into another.

    Args:
        units: the units of the model, whose unit ids the units may name.
        source: the unit of the values.
        target: the unit they are converted into.
        what: the declaration the units belong to, which a problem names.

    Returns:
        The factor.

    Raises:
        ValueError: naming `what` and both units, for units which do not
            convert or whose conversion is no factor, a unit with an offset,
            e.g. a temperature in degree Celsius.
    """
    try:
        factor = float(units.quantity(1.0, source).to(target).m)
        offset = float(units.quantity(0.0, source).to(target).m)
    except _UNIT_ERRORS as err:
        raise ValueError(
            f"The unit '{source}' of {what} does not convert into '{target}': {err}"
        ) from err
    if offset != 0.0:
        raise ValueError(
            f"The unit '{source}' of {what} converts into '{target}' with an "
            f"offset, which is no factor."
        )
    return factor


def delivered_unit(
    model: SBMLModel, text: str, what: str, *, declared: bool = False
) -> DeliveredUnit:
    """Resolve a unit in the registry of a model, see `DeliveredUnit`.

    Args:
        model: the model, whose unit ids the unit may name.
        text: the unit, empty for values which carry none.
        what: the declaration of the unit, which a problem names.
        declared: whether a panel declares the unit, which a result then names
            by its declaration (`declared_unit`), else by the short form of
            pint (`shown_unit`).

    Raises:
        ValueError: naming the unit, for a text which is no unit of pint and
            no unit of the model.
    """
    return _resolved(model, text, what, declared=declared)


def unit_factor(
    model: SBMLModel, source: str, target: DeliveredUnit, what: str
) -> float:
    """Get the factor from a unit of the model into a delivered unit, 1 for none.

    Raises:
        ValueError: naming `what` and both units, for units which do not
            convert by a factor, see `_unit_factor`.
    """
    if target.unit is None:
        return 1.0
    return _unit_factor(model.uinfo, source, target.unit, what)


def output_times(panel: Panel) -> np.ndarray:
    """Get the output times of a run of a panel, in the time unit of the model.

    Args:
        panel: the panel.

    Returns:
        The grid of `points + 1` times from the `start` to the `end` of its
        simulation.
    """
    simulation = panel.simulation
    return np.linspace(simulation.start, simulation.end, simulation.points + 1)


def _run_times(panel: Panel) -> tuple[list[float] | None, np.ndarray | None]:
    """Get the output times of the simulation of a panel and the grid of its result.

    A simulation of the output `grid` without changes outputs the grid and its
    result is interpolated onto it, every time once, the state after a dose
    at its time, as a panel has always run. Every other simulation outputs its
    times exactly, as the plan of sbmlsim gives them, and is not interpolated:
    the grid with the times of its changes after the start for `grid`, its
    times for `times` and the steps of the integrator for `steps`; a time of a
    change after the start is two rows, the state before the change and the
    state after it (`output_rows`).

    The output times are in the time of the simulation and the grid is in the
    time of its result, shifted by the `time_shift` of the panel as the
    executor shifts the time of a result (`_shifted`), so the grid is the
    native times of the run.

    Args:
        panel: the panel.

    Returns:
        The output times of the simulation in the time unit of the model,
        `None` for the steps of the integrator, and the grid its result is
        interpolated onto, `None` for an exact output.
    """
    simulation = panel.simulation
    if simulation.output == "steps":
        return None, None
    if simulation.output == "times":
        return [float(time) for time in simulation.times], None
    grid = output_times(panel)
    if not simulation.changes:
        return grid.tolist(), _shifted(panel, grid)
    changes = {c.time for c in simulation.changes if c.time > simulation.start}
    return sorted({*(float(time) for time in grid), *changes}), None


def simulation_rows(panel: Panel) -> np.ndarray | None:
    """Get the times of the rows a run of a panel outputs, in the time of its simulation.

    They are the output times of its simulation (`_run_times`), a time of a
    change after the start of an exact output twice, the rows of the state
    before and after the change, without the `time_shift` of the simulation:
    the times its formulas read, e.g. the output times the scalars of a
    population are read against (`sbmlsim.serve.population.scalar_times`),
    and the one place the rows are worked out (`output_rows` shifts them).

    Args:
        panel: the panel.

    Returns:
        The times of the rows in the time unit of the model, `None` for the
        steps of the integrator, whose times the integration decides.
    """
    times, grid = _run_times(panel)
    if times is None:
        return None
    if grid is not None:
        return np.asarray(times, dtype=float)
    simulation = panel.simulation
    changes = {c.time for c in simulation.changes if c.time > simulation.start}
    rows = [row for time in times for row in ([time] * (2 if time in changes else 1))]
    return np.asarray(rows, dtype=float)


def output_rows(panel: Panel) -> np.ndarray | None:
    """Get the times of the rows a run of a panel outputs, in the time unit of the model.

    They are the rows of `simulation_rows`, which is what a reader of a recipe
    of a bundle outputs (`sbmlsim.serve.export`), in the time of the result:
    with the `time_shift` of the simulation added (`_shifted`).

    Args:
        panel: the panel.

    Returns:
        The times of the rows, `None` for the steps of the integrator, whose
        times the integration decides.
    """
    rows = simulation_rows(panel)
    return None if rows is None else _shifted(panel, rows)


def _shifted(panel: Panel, times: np.ndarray) -> np.ndarray:
    """Get times of a simulation of a panel in the time of its result.

    The `time_shift` of the simulation is added to them as the executor of
    the engine core adds it to the time of a result
    (`sbmlsim.simulator.executor_core`), one addition of doubles and none for
    no shift, so the times are the native times of a run by their bits.

    Args:
        panel: the panel.
        times: times in the time of its simulation, in the time unit of the
            model.

    Returns:
        The times with the shift.
    """
    shift = panel.simulation.time_shift
    return times + shift if shift != 0.0 else times


def delivered_times(
    model: SBMLModel, panel: Panel, times: Quantity
) -> tuple[tuple[float, ...], str | None]:
    """Get output times in the x unit of a panel, and that unit.

    The `end` and the `points` of a panel are in the time unit of the model,
    the `x_unit` it declares is the unit the times are delivered in, e.g. a
    day of a model of minutes as `end=1440` delivered in hours. It is the one
    conversion of the x of a run (`_times`) and of the x a static bundle of
    the panel carries (`sbmlsim.serve.export`).

    The unit is the one `_x_unit` resolves, the one the study data of the
    panel is delivered in as well, so the two cannot disagree.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        panel: the panel.
        times: the output times, in the time unit of the model.

    Returns:
        The times and their unit, which is `None` for a model whose time has
        no unit and a panel which declares none.

    Raises:
        ValueError: naming the declared unit and the time unit of the model,
            for an `x_unit` which is no unit of pint or of the model, or no
            time of it, see `_x_unit`.
    """
    delivered = _x_unit(model, panel)
    if delivered.unit is not None:
        times = times.to(delivered.unit)
    return tuple(float(time) for time in times.magnitude), delivered.text or None


def _times(
    model: SBMLModel, panel: Panel, result: ScanResult
) -> tuple[tuple[float, ...], str | None]:
    """Get the output times of a result in the x unit of the panel, and that unit.

    Args:
        model: the model of the panel, whose unit ids the unit may name.
        panel: the panel.
        result: the result of the scan of the run, on a grid of times.

    Returns:
        The times and their unit, see `delivered_times`.

    Raises:
        ValueError: naming the declared unit and the time unit of the model,
            for an `x_unit` which is no unit of pint or of the model, or no
            time of it, see `_x_unit`.
    """
    times = result.quantity(TIME)
    magnitude = np.asarray(times.magnitude, dtype=float)
    rows = output_rows(panel)
    if rows is not None and any(change.at for change in panel.simulation.changes):
        # the rows of the panel whatever its points ran, see `_row_index`
        return delivered_times(model, panel, model.Q(rows, str(times.units)))
    if magnitude.ndim > 1:
        # the native times of an exact output, one row per point of the grid,
        # which share their times; a point which did not integrate is `NaN`
        rows = magnitude.reshape(-1, magnitude.shape[-1])
        finite = [row for row in rows if np.all(np.isfinite(row))]
        times = model.Q(finite[0] if finite else rows[0], str(times.units))
    return delivered_times(model, panel, times)


@dataclass(frozen=True)
class _Sample:
    """The sample of the uncertainty of a model, see `_sample`.

    Attributes:
        fit: the fit the uncertainties of the parameters are named after,
            empty for a model whose uncertainties carry no name.
        values: the draws of every parameter which has a distribution, in the
            unit of the parameter in the model.
    """

    fit: str
    values: Mapping[str, Any]


@lru_cache(maxsize=_SAMPLES)
def _sample(path: Path, max_draws: int, seed: int) -> _Sample:
    """Draw the sample of the uncertainty of a model, once per model and seed.

    The sample is the Latin hypercube of the distrib distributions of the
    parameters of the model (`uncertainty_dimension`), of `max_draws` draws
    whatever a request asks for: a request runs the first ones of it, so the
    band of a model settles as a reader asks for more draws instead of
    jumping, and the band of the service is the band of its static bundle,
    which carries the same sample (`sbmlsim.serve.export`).

    Args:
        path: the SBML of the variant, the model a run integrates on.
        max_draws: the draws of the sample, the most a request may ask for.
        seed: the seed of the Latin hypercube.

    Returns:
        The sample, see `_Sample`; it is cached and never written into.

    Raises:
        ValueError: if no parameter of the model has a distribution.
    """
    # the sampling package reaches the fit and the experiment layers, which
    # import this one, so the draws are imported where they are drawn
    from sbmlsim.simulation.sampling.model_distributions import ModelDistributions

    read = ModelDistributions.read(path)
    dimension = read.dimension(draws=max_draws, seed=seed)
    return _Sample(fit=read.name, values=dict(dimension.values))


def _band(
    model: SBMLModel,
    panel: Panel,
    declared: PanelUncertainty,
    result: ScanResult,
    *,
    points: int,
    draws: int,
    times: int,
    fit: str,
    noise: Mapping[str, ObservationNoise],
) -> PanelBand:
    """Reduce the draws of a run to the band of every curve of its panel.

    The rows of the result are the points of the grid, each with its draws
    (`_scan`), so the sample of a point is its own and the band of a point is
    the percentiles of that sample, time by time: the levels
    `(1 - level) / 2` and `(1 + level) / 2` of the finite draws, the linear
    interpolation of their order statistics (`nan_quantile`). A draw which did
    not integrate is `NaN` and no member of them, and a time at which no draw
    integrated has no band.

    Args:
        model: the model of the panel, whose unit ids a curve may name.
        panel: the panel.
        declared: the uncertainty the panel declares, whose level the band is
            of.
        result: the result of the run of the draws.
        points: the points of the grid, 1 for a request of a point.
        draws: the draws of every point.
        times: the output times of a row.
        fit: the fit the uncertainty comes from.
        noise: the fitted noise of the observations of the curves which have
            one, see `panel_noise`, whose prediction bands the band carries.

    Returns:
        The band, see `PanelBand`.

    Raises:
        KeyError: for a curve which is no variable of the result.
        ValueError: naming both units, for a unit of a curve which is no unit
            of its values, see `curve_unit`.
    """
    # the band of a figure is the same reduction (`sbmlsim.plot.points`), so
    # the service and the figures of a report answer one band; the import is
    # here and not at the top because the plot layer reaches this one
    from sbmlsim.plot.points import nan_quantile

    low_level = (1.0 - declared.level) / 2.0
    high_level = (1.0 + declared.level) / 2.0
    band: dict[str, tuple[CurveBand, ...]] = {}
    prediction: dict[str, tuple[CurveBand, ...]] = {}
    # the curves of the draws themselves travel for a request of one point,
    # where their size is bounded; over a grid the band travels alone
    curves: dict[str, list[list[float]]] | None = {} if points == 1 else None
    index = _row_index(panel, result)
    for curve in panel.curves:
        values = _curve_values(model, curve, result, index).reshape(
            points, draws, times
        )
        if curves is not None:
            curves[curve.id] = values[0].tolist()
        over = np.moveaxis(values, 1, -1)
        low = nan_quantile(over, low_level)
        high = nan_quantile(over, high_level)
        band[curve.id] = tuple(
            CurveBand(low=tuple(low[point]), high=tuple(high[point]))
            for point in range(points)
        )
        if curve.id in noise:
            lower, upper = noise[curve.id].prediction_band(
                over, (low_level, high_level)
            )
            prediction[curve.id] = tuple(
                CurveBand(low=tuple(lower[point]), high=tuple(upper[point]))
                for point in range(points)
            )
    status = result.ds.get(STATUS)
    failed: tuple[int, ...] = ()
    if status is not None:
        flags = np.asarray(status.values).reshape(-1)
        failed = tuple(int(index) for index in np.flatnonzero(flags))
    return PanelBand(
        draws=draws,
        fit=fit,
        level=declared.level,
        band=band,
        curves=curves,
        failed=failed,
        noise=dict(noise),
        prediction=prediction,
    )


def panel_noise(
    noise: FittedNoise, model: SBMLModel, panel: Panel
) -> dict[str, ObservationNoise]:
    """Get the fitted noise of the observations of the curves of a panel.

    The noise of a curve is the one of the error group of its selection (the
    id of the curve, an observed quantity of a mapping of a fit) in any
    experiment, see `sbmlsim.fit.error_model.FittedNoise`, with `a` in the
    unit the values of the curve are delivered in. A curve of a linear
    conversion (the noise is one of the observable, not of its conversion) and
    one whose additive noise is in a unit of other dimensions get none, with
    a warning once per process, project, panel and curve
    (`sbmlsim.log.warn_once`),
    not one per request: they get the band of the draws alone.

    Args:
        noise: the fitted noise of the adopted fits of the project.
        model: the model of the panel, whose unit ids a curve may name.
        panel: the panel.

    Returns:
        The noise of every curve which has one, by the id of the curve.
    """
    found: dict[str, ObservationNoise] = {}
    if not noise or panel.simulation.uncertainty is None:
        return found
    project = f" of the project '{noise.project}'" if noise.project else ""
    for curve in panel.curves:
        one = noise.of(curve.id)
        if one is None:
            continue
        if curve.conversion is not None:
            warn_once(
                logger,
                "The curve '%s' of the panel '%s'%s converts its values, it has no "
                "prediction band of the noise of its observable.",
                curve.id,
                panel.id,
                project,
            )
            continue
        try:
            found[curve.id] = one.in_unit(curve_unit(model, curve).unit, model.Q)
        except ValueError as err:
            warn_once(
                logger,
                "The curve '%s' of the panel '%s'%s has no prediction band: %s",
                curve.id,
                panel.id,
                project,
                err,
            )
    return found


def _result(
    model: SBMLModel,
    panel: Panel,
    axes: tuple[GridAxis, ...],
    result: ScanResult,
) -> PanelResult:
    """Read the declared curves of a panel out of the result of its scan.

    Args:
        model: the model of the panel, whose unit ids a curve may name.
        panel: the panel.
        axes: the axes of the grid of the run.
        result: the result of the scan of the run, on a grid of times.

    Returns:
        The result of the panel.

    Raises:
        KeyError: for a curve which is no variable of the result.
        ValueError: naming both units, for an `x_unit` which is no time unit
            of the model, see `_times`, and for a unit of a curve which is no
            unit of its values, see `curve_unit`.
    """
    x, x_unit = _times(model, panel, result)
    curves: dict[str, list[list[float]]] = {}
    units: dict[str, str | None] = {X: x_unit}
    index = _row_index(panel, result)
    delivered, _ = panel_curve_units(model, panel)
    # a row per point of the grid; a point which did not integrate before its
    # first step, e.g. towards a steady state, has no time and no values
    rows = math.prod(len(axis.values) for axis in axes)
    for curve in panel.curves:
        values = _curve_values(model, curve, result, index).reshape(rows, len(x))
        curves[curve.id] = values.tolist()
        units[curve.id] = delivered[curve.id].text or None
    status = result.ds.get(STATUS)
    failed: tuple[int, ...] = ()
    if status is not None:
        flags = np.asarray(status.values).reshape(-1)
        failed = tuple(int(index) for index in np.flatnonzero(flags))
    return PanelResult(
        x=x,
        dims=axes,
        curves=curves,
        units=units,
        failed=failed,
        interrupted=interrupted(result),
    )


def interrupted(result: ScanResult) -> bool:
    """Whether a point of a run may have failed by the wall clock deadline.

    A deadline (`python -m sbmlsim.serve --timeout`) makes whether a point
    completes depend on the load of the machine, so the run and its answer are
    kept in no cache of the service: neither in the runs a panel shares nor in
    the answers `GET /api/sim/{spec_hash}` serves as immutable, and the next
    request of the state runs it again. A failure of the model, e.g. an
    integration which fails, is a fact of the model and stays cached.

    A run keeps the messages of its first `MAX_ERRORS` failed points; a failed
    point beyond them is taken as interrupted under a deadline, since its
    message is not known.

    Args:
        result: the result of a run of `on_error="flag"`.

    Returns:
        Whether a failed point names the deadline, or a failed point has no
        message while the runtime has a deadline.
    """
    status = result.ds.get(STATUS)
    if status is None:
        return False
    failed = int(np.count_nonzero(np.asarray(status.values)))
    if failed == 0:
        return False
    messages = [str(one) for one in result.ds.attrs.get("errors", ())]
    if any(model_core.is_deadline_message(one) for one in messages):
        return True
    return failed > len(messages) and model_core.runtime_timeout_ms() > 0


def _curve_values(
    model: SBMLModel, curve: PanelCurve, result: ScanResult, index: np.ndarray | None
) -> np.ndarray:
    """Read the values of a curve out of the result of a run, as they are delivered.

    The values are converted into the unit of the curve, the one its
    conversion converts from for a curve of a conversion (`value_unit`), and
    then converted linearly (`sbmlsim.panel.LinearConversion.apply`), and
    their rows are the rows of the output of the panel (`_row_index`).

    Args:
        model: the model of the panel, whose unit ids a curve may name.
        curve: the curve.
        result: the result of the run.
        index: the rows of the output of every point or of all of them, see
            `_row_index`, `None` for a result whose rows are the ones of the
            panel.

    Returns:
        The values, of one row per point (and draw) of the run, flat for a
        result of one time axis.
    """
    quantity = result.quantity(curve.id)
    unit = value_unit(model, curve)
    if unit.unit is not None:
        quantity = quantity.to(unit.unit)
    values = np.asarray(quantity.magnitude, dtype=float)
    if index is not None and index.ndim == 1:
        values = values.reshape(-1, values.shape[-1])[:, index]
    elif index is not None:
        values = np.take_along_axis(values.reshape(index.shape[0], -1), index, axis=1)
    if curve.conversion is not None:
        values = curve.conversion.apply(values)
    return values


def _row_index(panel: Panel, result: ScanResult) -> np.ndarray | None:
    """Get the rows of the output of a panel of changes of states of its knobs.

    The output of a panel has two rows at the time of every change after its
    start, the state before the change and the state after it (`output_rows`),
    whatever state of the knobs runs it: a time of a change of a state its
    point is not at, e.g. of the protocol of another choice of its knob
    (`sbmlsim.panel.PanelChange.at`), is a time the point outputs once, and
    that row is its two rows, the state before and after a change which does
    not happen. So every point of a run has the rows of the panel, which a
    page draws over one x, and a page which runs the recipe of a bundle adds
    them alike.

    Args:
        panel: the panel.
        result: the result of its run, of the native times of every point.

    Returns:
        The index of the native row of every row of the output, one for every
        point (and draw) of the run, or one of all of them for a run whose
        points share their native times; `None` for a run whose rows are the
        rows of the panel, for a panel without a change of a state and for the
        steps of the integrator.
    """
    rows = output_rows(panel)
    if rows is None or not any(change.at for change in panel.simulation.changes):
        return None
    times = np.asarray(result.quantity(TIME).magnitude, dtype=float)
    # the second row of every time of the output which is twice in it
    second = np.zeros(len(rows), dtype=bool)
    second[1:] = rows[1:] == rows[:-1]

    def of(native: np.ndarray, k: int) -> np.ndarray:
        """Get the native row of every row of the output of one point."""
        finite = native[np.isfinite(native)]
        if finite.size == 0:
            # a point which did not integrate, whose values are `NaN`
            return np.zeros(len(rows), dtype=np.intp)
        doubled = finite[1:][finite[1:] == finite[:-1]]
        index = np.cumsum(~second | np.isin(rows, doubled)) - 1
        if index[-1] != finite.size - 1:
            raise RuntimeError(
                f"The point {k} of a run of the panel '{panel.id}' outputs "
                f"{finite.size} rows, which are not the {len(rows)} rows of the "
                f"panel with the changes of its state."
            )
        return index

    if times.ndim == 1:
        # the points share their times, which are the rows of the panel when
        # the changes of every time of a change of the panel are among them
        index = of(times, 0)
        return None if len(times) == len(rows) else index
    times = times.reshape(-1, times.shape[-1])
    return np.stack([of(native, k) for k, native in enumerate(times)])
