"""The interactive panel of a model: its knobs, curves, study data and simulation.

A model declares its interactive surface in an annotation of its SBML: the
knobs a reader turns, the curves which are drawn, the study data under them and
the simulation they run. This module is the declaration itself, frozen and
picklable data, and the versioned wire contract `panel/2` which a renderer
sees: `panel_payload` gives the JSON of a panel and `panel_from_payload` reads
it back, each the inverse of the other for every field.

The `App` of a model is the surface above these panels: a nav of `AppPage`s,
each a list of panel ids with the `Scenario`s a reader picks from, named
states of their knobs, the `AppVariant`s a reader switches between and the
citation, the DOI and the licenses of the provenance footer, so a model app is
configuration and no code of its own. It is the declaration of the project
(`Project.app`) and no part of the SBML, since pages and navigation are no
model semantics, and it carries the contract `APP_CONTRACT` of its own
(`app_payload`, `app_from_payload`): a renderer of an app reads its version and
the one of every panel it places. A page names the panels of the model, which
the declaration cannot check itself, since a project is imported without its
SBML; it is checked where the models of a service are registered
(`sbmlsim.serve.runner.ModelRegistry.of`), before any request.

A `MapPanel` colours the polygons of a geometry, e.g. the zones of a lobule,
by readouts of a run over time, one map per readout, and shows the time
courses of a zone a reader clicks; it carries the contract `MAP_CONTRACT` of
its own (`map_payload`, `map_from_payload`). A `LiveFigure` is a figure of a
simulation experiment whose curves a renderer simulates, the static spec
`figure/1` with the bindings of its curves to simulations, of the contract
`LIVE_CONTRACT` (`live_payload`, `live_from_payload`); a model declares it by
reference to its experiment (`ExperimentFigure`), and `sbmlsim.live` derives
it. A map panel and a live figure each run as a `Panel` (`MapPanel.run_panel`,
`LiveFigure.run_panel`), so the service and a renderer which simulates a panel
itself run them as they run a panel. A region of the figure of an app may
open knobs (`AppFigure.knobs`), so a drawing of a setup is a control panel.

A change of a simulation (`PanelChange`) sets a value or a formula over the
state just before it, e.g. a medium change of a reservoir, and may belong to a
state of the knobs (`PanelChange.at`), so a choice knob selects a protocol of
changes, which a page may scan as it scans any knob. A curve and a readout of a
map may deliver their values through a linear conversion (`LinearConversion`),
e.g. a living fraction as the percent of dead cells.

A panel may declare reference bands of its value axis (`PanelBand`), e.g.
the therapeutic range of a drug, which a renderer shades across the plot
beneath the curves and the study data; `panel/2` added them to `panel/1`.

A simulation may start from the steady state of its condition
(`PanelSteadyState`), which every point equilibrates again in the condition
of its knobs, and may shift the time it delivers (`PanelSimulation.time_shift`),
e.g. a day of run in before the dose of an experiment. A bound curve of a live
figure is drawn over the rows of one simulation or as one point per
simulation (`LiveBinding.points`), each read at one time (`LiveBinding.at`),
e.g. the amount excreted at the end over the points of a scan.

A `PopulationPanel` draws virtual patients from distributions which may read
its knobs (`PanelPopulation`), some of which may be unknown (`Knob.optional`),
simulates every patient over the values of a scan of one knob
(`PanelScanAxis`) and shows the scalars of the runs (`PanelScalar`) as boxes
and the draws as histograms (`ScalarBoxPlot`, `DrawHistogram`); it carries the
contract `POPULATION_CONTRACT` of its own (`population_payload`,
`population_from_payload`) and runs as a `Panel` too
(`PopulationPanel.run_panel`). A knob which is not optional dumps as it did, so
the contracts before it are unchanged.

The module is pure data: it imports pydantic and the standard library only,
and the distributions of a population (`sbmlsim.population.distributions`),
which import nothing else, no simulator, no libsbml and no project, so
`sbmlsim.project` imports it for the fields `Project.panels` and
`Project.app`. The exceptions are imported where they are used: the check of
the name of a colour map (`ColorScaleSpec`), which reads the maps of the
renderer from the bindings of sbmlsim-core when a scale is validated, and the
compiler of a population and the parser of its formulas, which a population
panel reads where it is validated and compiled (`PopulationPanel.compiled`,
`PopulationPanel.selections`).

The hard limits `MAX_END`, `MAX_POINTS`, `MAX_KNOBS`, `MAX_GRID` and
`MAX_CURVES` bound what a panel declares and what a request of a grid over its
knobs may ask for. The declaration of a panel carries them, so a renderer
knows the limits of the endpoint it talks to without a contract of its own.
"""

import functools
import itertools
import re
import threading
from collections import Counter
from collections.abc import Callable, Mapping
from collections.abc import Set as AbstractSet
from pathlib import PurePosixPath, PureWindowsPath
from typing import (
    TYPE_CHECKING,
    Annotated,
    Any,
    Final,
    Literal,
    Self,
    assert_never,
    override,
)

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    field_validator,
    model_validator,
)

from sbmlsim.panel_drawing import check_drawing
from sbmlsim.population.distributions import (
    DEFAULT_BINS,
    MAX_POPULATION_COORDINATES,
    Draw,
    LogNormal,
    Measured,
    MultivariateNormal,
    Normal,
)
from sbmlsim.population.symbols import KNOWN_PREFIX, RESERVED_PREFIXES

if TYPE_CHECKING:
    from sbmlsim.population.compiler import CompiledPopulation

__all__ = [
    "APP_CONTRACT",
    "CONTRACT",
    "DEFAULT_BINS",
    "DRAW_PREFIX",
    "KNOB_ICONS",
    "LIVE_CONTRACT",
    "MAP_CONTRACT",
    "MAX_BANDS",
    "MAX_BINDINGS",
    "MAX_BINS",
    "MAX_CHANGES",
    "MAX_CURVES",
    "MAX_DOSES",
    "MAX_DRAWS",
    "MAX_END",
    "MAX_FIGURE_BYTES",
    "MAX_GRID",
    "MAX_INFORMATION_FIGURE_BYTES",
    "MAX_KNOBS",
    "MAX_LIVE_SIMULATIONS",
    "MAX_MAP_CURVES",
    "MAX_OUTPUT_TIMES",
    "MAX_POINTS",
    "MAX_POLYGONS",
    "MAX_POPULATION_COORDINATES",
    "MAX_READOUTS",
    "MAX_SCALARS",
    "MAX_SCAN_VALUES",
    "POPULATION_CONTRACT",
    "POPULATION_RESULT_CONTRACT",
    "App",
    "AppFigure",
    "AppPage",
    "AppVariant",
    "Choice",
    "ColorScaleSpec",
    "ContractError",
    "DrawHistogram",
    "ExperimentFigure",
    "Knob",
    "LinearConversion",
    "LiveBinding",
    "LiveFigure",
    "MapGeometry",
    "MapMark",
    "MapPanel",
    "MapReadout",
    "PagePart",
    "PageScan",
    "Panel",
    "PanelBand",
    "PanelChange",
    "PanelCurve",
    "PanelData",
    "PanelDosing",
    "PanelPopulation",
    "PanelScalar",
    "PanelScanAxis",
    "PanelSimulation",
    "PanelSteadyState",
    "PanelUncertainty",
    "PopulationPanel",
    "PopulationPlot",
    "ScalarBoxPlot",
    "Scenario",
    "app_from_payload",
    "app_payload",
    "dose_times",
    "live_from_payload",
    "live_payload",
    "map_from_payload",
    "map_payload",
    "panel_from_payload",
    "panel_payload",
    "population_from_payload",
    "population_payload",
]

#: the version of the wire contract of a panel, in every payload; `panel/2`
#: added the reference bands of a panel (`Panel.bands`) to `panel/1`, which a
#: renderer of `panel/1` would not draw. It is a version line of its own,
#: beside the annotation namespace `ns/panel/2` of `sbmlsim.panel_sbml`
CONTRACT: Final = "panel/2"

#: the version of the wire contract of the app of a model, in every payload of
#: it, see `app_payload`
APP_CONTRACT: Final = "app/1"

#: the version of the wire contract of a map panel, see `map_payload`
MAP_CONTRACT: Final = "mappanel/1"

#: the version of the wire contract of a live figure, see `live_payload`
LIVE_CONTRACT: Final = "livefigure/2"

#: the version of the wire contract of a population panel, see
#: `population_payload`
POPULATION_CONTRACT: Final = "populationpanel/1"

#: the version of the wire contract of the result of a population panel, the
#: answer of a run of its virtual patients over its scan
POPULATION_RESULT_CONTRACT: Final = "populationresult/1"

#: the largest end of the simulation of a panel, in the time unit of its model,
#: and the largest magnitude of its negative start; the end is declared by a
#: model and never by a request, so the bound catches an error of a
#: declaration, and the work of a request is bounded by `MAX_POINTS`,
#: `MAX_OUTPUT_TIMES`, `MAX_LIVE_SIMULATIONS` and the steps of the integrator
MAX_END: Final = 1e6
#: the most bytes of the inline svg of the figure of an app, see `AppFigure`
MAX_FIGURE_BYTES: Final = 512 * 1024
#: the most bytes of the svg file of the information figure of an app, see
#: `App.information_figure`
MAX_INFORMATION_FIGURE_BYTES: Final = 1024 * 1024
#: the most output points of the simulation of a panel
MAX_POINTS: Final = 2000
#: the most knobs of a panel, which are the most a request may set or grid
#: over; the work of a request is bounded by `MAX_GRID` and `MAX_POINTS`, and a
#: knob which is not gridded is one value of the pre-initialization
MAX_KNOBS: Final = 16
#: the largest product of the sizes of the grid of a request
MAX_GRID: Final = 64
#: the most curves of a panel
MAX_CURVES: Final = 16
#: the names of the icons a knob may name (`Knob.icon`), which sbmlsim-web draws
#: left of the label of the knob, one drawing of its own per name; a renderer
#: which does not know a name draws no icon, and a declaration names no other
KNOB_ICONS: Final = (
    "liver",
    "kidney",
    "heart",
    "blood-flow",
    "scalpel",
    "body-weight",
    "age",
    "sex",
    "pill",
    "clock",
    "food",
    "drug-interaction",
    "gene",
    "temperature",
    "pump",
    "oxygen",
)
#: the most doses a dosing protocol of a panel gives after its first one, see
#: `dose_times`
MAX_DOSES: Final = 1000
#: the most draws of the uncertainty of a panel, which a request runs on top of
#: the points of its grid
MAX_DRAWS: Final = 256
#: the most timed changes of the simulation of a panel, see `PanelChange`
MAX_CHANGES: Final = 1000
#: the most output times of a simulation of the output `times`, the times of
#: a simulation of an experiment, see `PanelSimulation.times`
MAX_OUTPUT_TIMES: Final = 20000
#: the most polygons of the geometry of a map, see `MapGeometry`
MAX_POLYGONS: Final = 1024
#: the most readouts of a map panel, one map each, see `MapPanel`
MAX_READOUTS: Final = 8
#: the most selections the run of a map panel keeps: the targets of its
#: readouts and the curves of its zones, see `MapPanel.run_panel`
MAX_MAP_CURVES: Final = 1024
#: the most simulations of a live figure, see `LiveFigure`
MAX_LIVE_SIMULATIONS: Final = 256
#: the most elements of a live figure which are bound to a simulation
MAX_BINDINGS: Final = 1024
#: the most values of a scan of a page, one curve each in every panel of the
#: page, see `PageScan`; the scan of a panel is one request of a grid of these
#: values, which `MAX_GRID` bounds as well
MAX_SCAN_VALUES: Final = 16
#: the most reference bands of the value axis of a panel, see `Panel.bands`
MAX_BANDS: Final = 4
#: the most scalars of a population panel, see `PopulationPanel.scalars`
MAX_SCALARS: Final = 8
#: the largest seed of a population, the largest seed of 64 bits the designs
#: of sbmlsim-core draw the scores of its patients with, see `PanelPopulation`,
#: and of the draws of distrib of a panel, see `PanelSimulation.seed`
MAX_SEED: Final = 2**64 - 1
#: the most bins of a histogram of a draw of a population, see `DrawHistogram`
MAX_BINS: Final = 100
#: the prefix of the curve of a draw in the run of a population panel, the
#: drawn value of a patient as a selection of its run, see
#: `PopulationPanel.run_panel`; no id of a knob, a scalar, a draw or a target
#: of a population panel takes it
DRAW_PREFIX: Final = "panel_draw__"

#: a panel and its parts forbid unknown fields and do not change
_CONFIG = ConfigDict(extra="forbid", frozen=True)

#: the shape of the dataset of a series of the study data: the id of a figure
#: or a table of a study, e.g. `Beermann1976_Fig2`, which names the study and
#: the file of the data of the project (`sbmlsim.data.load_pkdb_dataframe`).
#: It is no path: a separator, a dot and a drive are refused where a panel is
#: read, so a declaration can never name a file outside of that data and no
#: reader of a panel has to resolve a path to find out, see `PanelData`.
_DATASET = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")


def _has_text(value: str) -> str:
    """Check that a text of a declaration is not empty.

    An empty text is written into the annotation of a model as no attribute
    (`sbmlsim.panel_sbml`) and read back as the default of its field: a
    required text would then be missing and an optional one `None`, so the
    declaration would not survive its own SBML. A text which says nothing is
    therefore refused where it is declared, and an optional one which is not
    given is `None`.

    Args:
        value: the text.

    Returns:
        The text as it is.

    Raises:
        ValueError: for a text which is empty or only white space.
    """
    if not value.strip():
        raise ValueError("a text of a panel is not empty; leave out one which is none")
    return value


#: a text of a declaration which is not empty, see `_has_text`
type _Text = Annotated[str, AfterValidator(_has_text)]


def _doi_or_none(value: str | None) -> str | None:
    """Read a DOI of an app, `None` for one which is not given or blank.

    `sbmlsim.release.settings.ReleaseSettings.doi` is `None` or empty for a
    model which has no DOI yet, so an app which passes it on has none either,
    and the provenance footer shows no DOI line for it.

    Args:
        value: the DOI.

    Returns:
        The DOI without the white space around it, `None` without one.
    """
    if value is None or not value.strip():
        return None
    return value.strip()


#: the DOI of an app, `None` without one, see `_doi_or_none`
type _Doi = Annotated[str | None, AfterValidator(_doi_or_none)]
#: a number of a declaration, which is finite: a bound, a default or a value
#: of infinity or `NaN` has no JSON and no point of a grid
type _Number = Annotated[float, Field(allow_inf_nan=False)]

#: the shape of the id of a page and of a variant of an app: an SBML `SId`,
#: a letter or `_` and then letters, digits and `_`. The id of a page is the
#: one a link of the app names, so it is no path, no separator and no dot.
_SID = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


class ContractError(ValueError):
    """A payload which is of none of the contracts of this package.

    The contracts are `CONTRACT`, the one of a panel, and `APP_CONTRACT`, the
    one of the app of a model.
    """


class Choice(BaseModel):
    """One choice of a knob, e.g. a dose of a tablet.

    It is a choice of a knob of the kind `choice` and a named stop of one of
    the kind `range`, see `Knob.choices`.

    Attributes:
        label: the choice as it is shown, e.g. `"12.5 mg"`.
        value: the value the knob sets, in its unit.
    """

    model_config = _CONFIG

    label: _Text
    value: _Number


class Knob(BaseModel):
    """A knob of a panel: an entity of the model a reader sets, or an input of one.

    A knob of the kind `range` has the bounds `min` and `max` and a grid of
    `steps` points over them, one of the kind `choice` its `choices`; see
    `values`. A range knob may carry `choices` as well, its named stops: points
    of its range with a label, e.g. the stages of a renal impairment on a
    slider of the creatinine clearance, which a renderer offers as a select of
    stops next to the slider. They are no grid and no kind of their own: the
    grid of a range knob is its `steps` whatever its stops are.

    Attributes:
        id: the id of the knob, the key of its value in a request and the id
            of its axis in a grid.
        label: the knob as it is shown, e.g. `"renal function"`.
        target: the entity of the model the knob sets, a selection of the
            simulation, e.g. `"PODOSE_hctz"`; `None` for a knob which sets no
            entity itself and is an input of the formulas of the derived
            targets of the panel (`PanelSimulation.derived`), e.g. a
            creatinine clearance from which the renal function is computed.
            Such a knob is read by a formula, which the service checks when it
            starts (`sbmlsim.serve.runner.ModelRegistry.of`).
        unit: the unit of the values, the unit of the target without; a knob
            without a target and without a unit carries values of no unit.
        kind: `range` for a knob of bounds, `choice` for one of choices.
        min: the smallest value of a range knob.
        max: the largest value of a range knob.
        steps: the points of the grid of a range knob, at most `MAX_GRID`,
            see `values`.
        choices: the choices of a choice knob, in their order, or the named
            stops of a range knob, each inside its bounds.
        default: the value the knob starts at, inside the bounds of a range
            knob, which need not be a stop, and one of the values of a choice
            knob; the value the formulas of a population read for an optional
            knob whose value is unknown.
        optional: whether the value of the knob may be unknown, e.g. a liver
            volume which was not measured: a knob of a population panel
            (`PopulationPanel`), which sets no target and is read by the
            formulas of its population, each with its default when it is
            unknown, and the flag `known_<id>`. A panel, a map panel and a
            live figure have no optional knob. A dump of a knob which is not
            optional leaves the field out, so the payloads of the contracts
            before it are the ones they were.
        icon: the icon a renderer draws left of the label, which says what
            the knob changes, e.g. `"liver"` or `"pump"`: one of `KNOB_ICONS`,
            none without. It is presentational, a renderer which ignores it
            draws the same curves, so it is no field of a contract version of
            its own; a dump of a knob without an icon leaves the field out, so
            the payloads of such knobs are the ones they were.
    """

    model_config = _CONFIG

    id: _Text
    label: _Text
    target: _Text | None = None
    unit: _Text | None = None
    kind: Literal["range", "choice"] = "range"
    min: _Number | None = None
    max: _Number | None = None
    steps: int = Field(default=5, ge=2, le=MAX_GRID)
    choices: tuple[Choice, ...] = ()
    default: _Number
    optional: bool = Field(default=False, exclude_if=lambda optional: not optional)
    icon: str | None = Field(default=None, exclude_if=lambda icon: icon is None)

    @model_validator(mode="after")
    def _check_icon(self) -> Self:
        """Check that the icon of the knob is one of `KNOB_ICONS`.

        Raises:
            ValueError: naming the knob, its icon and every name of
                `KNOB_ICONS`, for an icon which is none of them, which no
                renderer draws.
        """
        if self.icon is not None and self.icon not in KNOB_ICONS:
            raise ValueError(
                f"The knob '{self.id}' names the icon '{self.icon}', which is no "
                f"icon of a knob; the icons are {list(KNOB_ICONS)} (`KNOB_ICONS`)."
            )
        return self

    @model_validator(mode="after")
    def _check_optional(self) -> Self:
        """Check that an optional knob sets no target.

        Raises:
            ValueError: naming the knob and its target, for an optional knob
                with a target, which would set it to a value nobody knows.
        """
        if self.optional and self.target is not None:
            raise ValueError(
                f"The knob '{self.id}' is optional and sets the target "
                f"'{self.target}'; an optional knob sets no target, the formulas of "
                f"its population read it."
            )
        return self

    @model_validator(mode="after")
    def _check_kind(self) -> Self:
        """Check the knob against its kind.

        Raises:
            ValueError: for a range knob without its bounds, with bounds which
                are no interval, with a default outside them or with a stop
                outside them, and for a choice knob without choices, with more
                choices than `MAX_GRID`, the points a grid over it runs, or with
                a default which is no choice.
        """
        if self.kind == "range":
            if self.min is None or self.max is None:
                raise ValueError(
                    f"The range knob '{self.id}' needs the bounds 'min' and 'max'."
                )
            if self.min >= self.max:
                raise ValueError(
                    f"The range knob '{self.id}' needs min < max, not "
                    f"min={self.min} and max={self.max}."
                )
            if not self.min <= self.default <= self.max:
                raise ValueError(
                    f"The default {self.default} of the knob '{self.id}' is outside "
                    f"its bounds [{self.min}, {self.max}]."
                )
            outside = [
                choice.value
                for choice in self.choices
                if not self.min <= choice.value <= self.max
            ]
            if outside:
                raise ValueError(
                    f"The stops {outside} of the range knob '{self.id}' are outside "
                    f"its bounds [{self.min}, {self.max}]; a stop is a point of the "
                    f"range of its knob."
                )
        elif not self.choices:
            raise ValueError(f"The choice knob '{self.id}' needs its choices.")
        elif len(self.choices) > MAX_GRID:
            # a grid over a choice knob runs its choices, so they are the points
            # of a request, which `MAX_GRID` bounds: a knob of more could never run
            raise ValueError(
                f"The choice knob '{self.id}' has {len(self.choices)} choices, more "
                f"than the {MAX_GRID} points of a grid over it (`MAX_GRID`)."
            )
        elif self.default not in [choice.value for choice in self.choices]:
            raise ValueError(
                f"The default {self.default} of the knob '{self.id}' is none of its "
                f"choices {[choice.value for choice in self.choices]}."
            )
        return self

    def values(self, n: int | None = None) -> tuple[float, ...]:
        """The values of the knob which a grid over it runs.

        Args:
            n: the number of points of a range knob, its `steps` without; the
                values of a choice knob are its choices whatever `n` is.

        Returns:
            The points from `min` to `max`, both included, for a range knob,
            whatever its stops are, the values of the choices for a choice
            knob.

        Raises:
            ValueError: for fewer than one point, and for a range knob without
                bounds, which `_check_kind` refuses.
        """
        if self.kind == "choice":
            return tuple(choice.value for choice in self.choices)
        count = self.steps if n is None else n
        if count < 1:
            raise ValueError(
                f"A grid over the knob '{self.id}' needs a point, not {count}."
            )
        low, high = self.min, self.max
        if low is None or high is None:  # a range knob has both, see `_check_kind`
            raise ValueError(f"The range knob '{self.id}' has no bounds.")
        if count == 1:
            return (low,)
        # the weighted form keeps a decimal grid exact, where the affine one
        # does not: `0.2 + 2 * 0.2` is 0.6000000000000001, `(0.2 * 2 + 1.0 * 2)
        # / 4` is 0.6, and the ends are the bounds themselves
        last = count - 1
        inner = [(low * (last - i) + high * i) / last for i in range(1, last)]
        return (low, *inner, high)


def _check_not_optional(what: str, knobs: tuple[Knob, ...]) -> None:
    """Check that the knobs of a declaration other than a population are not optional.

    Args:
        what: the declaration, which a problem names, e.g. `the panel 'x'`.
        knobs: its knobs.

    Raises:
        ValueError: naming the knob and the declaration, for an optional knob,
            which only a population panel reads (`Knob.optional`).
    """
    for knob in knobs:
        if knob.optional:
            raise ValueError(
                f"The knob '{knob.id}' of {what} is optional; an optional knob "
                f"belongs to a population panel (`PopulationPanel`), whose "
                f"formulas read its default when its value is unknown."
            )


class LinearConversion(BaseModel):
    """A linear conversion of the values of a curve or of a readout of a map.

    A value is first converted into `unit`, then delivered as `factor * value
    + offset` in the unit of its curve or readout, e.g. the living fraction of
    a zone, which is 1 for a zone of living cells, as the percent of dead
    cells, `100 * (1 - alive)`: `LinearConversion(factor=-100, offset=100)` of
    a readout of the unit `"%"`. The unit the values are delivered in is the
    one the curve or the readout declares, as it is and not checked against
    the unit of the values, as a series of the study data with a unit of its
    own (`PanelData.unit`). The service and the recipe of a bundle compute the
    two operations alike, the product and then the sum, so a page which runs
    the recipe delivers the values of the service to the bit.

    Attributes:
        factor: the factor of the value.
        offset: the value added after the factor.
        unit: the unit the value is converted into first, which the model gives
            its selection without.
    """

    model_config = _CONFIG

    factor: _Number = 1.0
    offset: _Number = 0.0
    unit: _Text | None = None

    def apply(self, values: Any) -> Any:
        """Convert values in `unit`, `factor * values + offset`.

        Args:
            values: a number or an array of numbers, in `unit`.

        Returns:
            The converted values; an offset of 0 adds nothing, so a conversion
            of a factor alone is the product to the bit.
        """
        product = values * self.factor
        return product if self.offset == 0.0 else product + self.offset


class PanelCurve(BaseModel):
    """A curve of a panel: one output of the simulation over the time.

    Attributes:
        id: the id of the curve, a selection of the model, e.g. `"[Cve_hctz]"`,
            and the key of its values in a result.
        label: the curve as it is shown, its entry in the legend.
        unit: the unit of the values, the unit of the selection without; the
            unit of the converted values for a curve of a `conversion`, which
            it then declares.
        scale: the scale the value axis of the panel opens on, `linear` or
            `log`; the curves of a panel share that axis and declare one
            scale, see `Panel._check_scales`.
        conversion: the linear conversion of the values, see
            `LinearConversion`; `None` delivers them in `unit` as they convert.
    """

    model_config = _CONFIG

    id: _Text
    label: _Text
    unit: _Text | None = None
    scale: Literal["linear", "log"] = "linear"
    conversion: LinearConversion | None = None

    @model_validator(mode="after")
    def _check_conversion(self) -> Self:
        """Check that a curve of a conversion declares the unit it delivers.

        Raises:
            ValueError: naming the curve, for a conversion without a `unit` of
                the curve, whose values would carry the unit of the model
                although they are not in it.
        """
        if self.conversion is not None and self.unit is None:
            raise ValueError(
                f"The curve '{self.id}' converts its values and declares no unit; "
                f"a converted curve declares the unit its values are delivered in."
            )
        return self


class PanelData(BaseModel):
    """The study data of a panel, drawn under its curves.

    The series is read from the data of the project the model belongs to, see
    `sbmlsim.serve.data`.

    Attributes:
        id: the id of the series, the key of its values in a result; the ids
            of the series of a panel are distinct, also of two series of one
            curve, e.g. of two studies.
        label: the series as it is shown, e.g. the study it comes from.
        curve: the curve of the panel the series belongs under, whose unit it
            is delivered in; its own `id` without, see `curve_id`. A curve
            which is set is a curve the panel declares, see
            `Panel._check_curves`.
        dataset: the dataset of the series, the id of a figure or a table of a
            study, e.g. `"Beermann1976_Fig2"`; it is no path, see `_DATASET`.
        x: the column of the times.
        y: the column of the values.
        yerr: the column of the error of the values, none without.
        sel: the rows of the dataset the series is, by the values of the
            columns which select them, e.g. `{"label": "hctz5po_4"}`, compared
            with the text of the values of a column; `None` (JSON `null`)
            selects the rows whose column is missing, e.g. the mean of a group
            of `{"individual": None}`, and the text `"nan"` is no missing
            value. One dataset holds several series, and a series without a
            selection is every row of its dataset.
        at: the knob state the series was measured under, by the id of the
            knob and the value it takes, e.g. `{"impairment": 0.08,
            "dose": 50.0}`; a series without it is drawn whatever the knobs
            are set to, which is right for data of a condition the panel does
            not vary. A knob the mapping does not name is not constrained, and
            a knob it names is a knob of the panel whose choices carry the
            value: a choice knob, or a range knob whose named stops do, see
            `Panel._check_data_at`.
        conversion: a quantity the values and their error are multiplied by
            before they are delivered, e.g. `"1/(297.7 g/mole)"` for the mass
            of a study which the model carries as a substance; none without.
        unit: the unit of the values, the one of its curve without, and the
            one of the dataset for a series whose own `id` is no curve of the
            panel, see `Panel.series_unit`. A unit the series declares itself
            is the unit its values are delivered in as it is and is not
            checked against the unit of its curve, so a series may be drawn on
            a scale of its own.
    """

    model_config = _CONFIG

    id: _Text
    label: _Text
    curve: _Text | None = None
    dataset: str
    x: _Text
    y: _Text
    yerr: _Text | None = None
    sel: Mapping[str, str | None] | None = None
    at: Mapping[str, _Number] | None = None
    conversion: _Text | None = None
    unit: _Text | None = None

    @property
    def curve_id(self) -> str:
        """The id of the curve the series belongs under, its own `id` without.

        It is the one place the default of `curve` lives: a series which
        declares none belongs under the curve of its own id, so a panel of one
        series per curve names it once, and a panel of two studies under one
        curve names the curve in both of them.
        """
        return self.curve if self.curve is not None else self.id

    @model_validator(mode="after")
    def _check_dataset(self) -> Self:
        """Check that the dataset is the id of a dataset and no path.

        Raises:
            ValueError: naming the dataset and the series, for a dataset which
                is no id of the shape of `_DATASET`, e.g. a path, a name of a
                path separator or a name of a dot.
        """
        if _DATASET.fullmatch(self.dataset) is None:
            raise ValueError(
                f"The dataset '{self.dataset}' of the series '{self.id}' is no "
                f"dataset id: a dataset is the id of a figure or a table of a "
                f"study, e.g. 'Beermann1976_Fig2', of letters, digits, '_' and "
                f"'-', and never a path."
            )
        return self


class PanelDosing(BaseModel):
    """A dosing protocol of a panel: the dose of a knob, repeated at an interval.

    The first dose is the value of the knob `dose` at the start, which the knob
    sets on its target as every knob does (its `target` is the `target` of the
    dosing). Every further dose adds the same value to the target at the times
    `k * interval`, `k = 1, 2, ...`, before the end of the dosing and of the
    simulation (`dose_times`): a change of the simulation which increments the
    target in the state before it, e.g. the oral dose `PODOSE_x` once daily
    (an interval of 24 h) for a week (a duration of 7 days). The model is not
    changed. An interval of 0 is a single dose.

    Attributes:
        target: the entity of the model the doses are added to, an `SId`; the
            target of the knob `dose`.
        dose: the id of the knob of the dose.
        interval: the id of the knob of the interval between two doses, a time
            in the unit it declares (the time unit of the model without), 0
            for a single dose.
        duration: the id of the knob of the time the doses are given, in the
            unit it declares (the time unit of the model without); `None`
            gives them until the end of the simulation.
    """

    model_config = _CONFIG

    target: _Text
    dose: _Text
    interval: _Text
    duration: _Text | None = None

    @model_validator(mode="after")
    def _check_target(self) -> Self:
        """Check that the target is an `SId`.

        Raises:
            ValueError: naming the target, for a target which is no `SId`.
        """
        if _SID.fullmatch(self.target) is None:
            raise ValueError(
                f"The target '{self.target}' of a dosing is no SId: it is an "
                f"entity of the model, a letter or '_' and then letters, digits "
                f"and '_'."
            )
        return self


def dose_times(interval: float, duration: float | None, end: float) -> list[float]:
    """Get the times of the doses of a dosing protocol after its first dose.

    They are `k * interval` for `k = 1, 2, ...` while they are before the end
    of the dosing (`duration`) and before the `end` of the simulation, at most
    `MAX_DOSES`, all in the time unit of the model: the arithmetic of the
    request of a renderer which simulates a panel itself (`panelbundle/7`),
    so both give the same times.

    Args:
        interval: the interval between two doses, a single dose for one which
            is not positive.
        duration: the time the doses are given, until the end without.
        end: the end of the simulation.

    Returns:
        The times, ascending; none for a single dose.
    """
    if not interval > 0.0:
        return []
    until = end if duration is None else min(duration, end)
    times = []
    for k in range(1, MAX_DOSES + 1):
        time = k * interval
        if not time < until:
            break
        times.append(time)
    return times


class PanelChange(BaseModel):
    """A change of a simulation of a panel: a value set on an entity at a time.

    It is the timed change of a simulation of an experiment which a live figure
    runs (`LiveFigure`, `sbmlsim.live.live_figures`), e.g. the medium changed
    at two hours, already in the units of the model: the time in the time unit
    of the model and the value in the unit of its target, which the
    simulation sets in the state before the change, as a `Change` of
    `sbmlsim.simulation` does.

    The value is a number or a formula, e.g. the medium change of a reservoir
    `(1 - 0.5)*[X_res] + 0.5*X_fresh`, the math of PEtab over the selections
    of the model (`S` the amount of a species, `[S]` its concentration, the id
    of a parameter or a compartment), the knobs of the panel, `time` and
    numbers, with the semantics of the changes of an experiment (PEtab v2):
    every value of one time is evaluated with the state just before the
    change, and then all of them are set at once. A formula sees a knob as the
    number it carries in the unit it declares, as a derived target does
    (`PanelSimulation.derived`), and its result is the value of the target in
    the unit of the model. The service checks the symbols of a formula when it
    starts (`sbmlsim.serve.runner.ModelRegistry.of`): every one is a knob of
    the panel or a selection of the model, and none is both.

    A change may belong to a state of the knobs (`at`), the condition of a
    protocol of changes, e.g. a choice knob `medium` of the choices none, one
    change at 3 h and two changes at 2 h and 4 h, whose changes each name
    the choice they belong to: the simulation of a state of the knobs runs the
    changes without `at` and the ones whose `at` it is at.

    Attributes:
        time: the time of the change, in the time unit of the model, within
            the simulation.
        target: the entity of the model the change sets, a selection: `S`
            the amount of a species, `[S]` its concentration, the id of a
            parameter or a compartment.
        value: the value, in the unit of the target in the model; `None` for a
            change of a formula.
        formula: the formula of the value, see above; `None` for a change of a
            number. A change has a value or a formula, one of them.
        at: the state of the knobs the change belongs to, by the id of the knob
            and the value it takes, which is one of the choices of a choice
            knob or of the named stops of a range knob, as the state of a
            series of the study data (`PanelData.at`, `Panel._check_changes`);
            `None` for a change of every state.
    """

    model_config = _CONFIG

    time: _Number
    target: _Text
    value: _Number | None = None
    formula: _Text | None = None
    at: Mapping[str, _Number] | None = None

    @field_validator("at")
    @classmethod
    def _no_empty_state(
        cls, value: Mapping[str, float] | None
    ) -> Mapping[str, float] | None:
        """Read an empty state of the knobs as none, a change of every state."""
        return value or None

    @model_validator(mode="after")
    def _check_value(self) -> Self:
        """Check that the change has a value or a formula, one of them.

        Raises:
            ValueError: naming the target and the time, for a change of both
                or of neither.
        """
        if (self.value is None) == (self.formula is None):
            raise ValueError(
                f"The change of '{self.target}' at {self.time} has "
                f"{'both a value and a formula' if self.value is not None else 'no value and no formula'}; "
                f"a change sets a number or the value of a formula, one of them."
            )
        return self

    def applies(self, state: Mapping[str, float]) -> bool:
        """Tell whether the change belongs to a state of the knobs.

        Args:
            state: the value of every knob by its id.

        Returns:
            Whether every knob of `at` takes its value in the state, true for a
            change without `at`.
        """
        return all(state.get(knob) == value for knob, value in (self.at or {}).items())

    def excludes(self, other: PanelChange) -> bool:
        """Tell whether no state of the knobs runs both changes.

        Args:
            other: another change.

        Returns:
            Whether the two belong to different values of one knob.
        """
        mine, theirs = self.at or {}, other.at or {}
        return any(knob in theirs and theirs[knob] != v for knob, v in mine.items())


class PanelUncertainty(BaseModel):
    """The uncertainty of the parameters of a model, which a panel draws as a band.

    The sample is drawn from the distributions the model carries - the
    `distrib` uncertainty of every parameter a fit estimated, see
    `sbmlsim.simulation.sampling.model_distributions` - and never from
    anything a panel states: a panel declares how many draws it wants of what
    its model knows, and a model which knows nothing carries no band.

    Attributes:
        draws: the draws a client asks for when its host names no number; a
            request which names none runs no draw at all, since the draws are
            the work of the band.
        max_draws: the draws of the sample, the most a request may ask for. A
            request for more is refused rather than cut, so a page never
            states a band it did not get.
        level: the level of the band, e.g. `0.9` for the 5th and the 95th
            percentile of the draws of every output time.
        seed: the seed the sample is drawn with, so the band of a bundle and
            the band of the service are the same band on every machine, at most
            `MAX_SEED`.
    """

    model_config = _CONFIG

    draws: int = Field(default=16, ge=1, le=MAX_DRAWS)
    max_draws: int = Field(default=64, ge=1, le=MAX_DRAWS)
    level: float = Field(default=0.9, gt=0.0, lt=1.0)
    seed: int = Field(default=0, ge=0, le=MAX_SEED)

    @model_validator(mode="after")
    def _check_draws(self) -> Self:
        """Check that the draws a client asks for are ones the sample holds.

        Raises:
            ValueError: naming both numbers, for a panel which asks for more
                draws than its sample holds.
        """
        if self.draws > self.max_draws:
            raise ValueError(
                f"The uncertainty asks for {self.draws} draws of a sample of "
                f"{self.max_draws}; a panel asks for at most the draws its sample "
                f"holds."
            )
        return self


class PanelSteadyState(BaseModel):
    """The steady state a simulation of a panel starts from.

    The model is pre-initialized with the pre-initialization of the
    simulation, the targets of the knobs and the derived targets, and
    integrated to the steady state of that condition, from which the
    simulation starts at its `start`, where its changes apply; see
    `sbmlsim.simulation.SteadyState`, whose criterion it carries. It is part
    of the one request of every point of a panel, so a knob of the condition
    equilibrates again, and a point whose condition reaches no steady state
    is a failed point.

    Attributes:
        absolute_tolerance: the absolute tolerance of the criterion of the
            steady state, positive.
        relative_tolerance: the relative tolerance of the criterion of the
            steady state, not negative.
        max_time: the longest time the model is integrated towards its steady
            state, in the time unit of the model, positive.
    """

    model_config = _CONFIG

    absolute_tolerance: float = Field(default=1e-8, gt=0.0, allow_inf_nan=False)
    relative_tolerance: float = Field(default=1e-6, ge=0.0, allow_inf_nan=False)
    max_time: float = Field(default=1e8, gt=0.0, allow_inf_nan=False)


class PanelSimulation(BaseModel):
    """The simulation a panel runs, the same for every point of its grid.

    Attributes:
        variant: the variant of the model, the default variant of the project
            without.
        start: the start of the simulation, in the time unit of the model, 0
            by default; it is below `end` and not below `-MAX_END`, e.g. the
            negative start of a simulation of an experiment with a run in
            before its dose (`LiveFigure`).
        end: the end of the simulation, in the time unit of the model; at most
            `MAX_END`.
        points: the intervals of the output times of the simulation, at most
            `MAX_POINTS`: `points + 1` times from `start` to `end`.
        x_unit: the unit the time axis of a result is delivered in, e.g.
            `"hr"` for a model whose time unit is minutes; `None` delivers it
            in the time unit of the model. The `end` and the `points` are in
            the time unit of the model whatever it is.
        preinit: the values of the pre-initialization which are no knob, e.g.
            the body weight, by the entity of the model they set.
        derived: the targets of the model which are computed from the knobs,
            by the target (an SBML `SId`) and its formula, a formula of the
            math of PEtab over the ids of the knobs of the panel and numbers,
            e.g. `{"f_renal_function": "min(crcl / 110, 1)"}`. A formula sees
            the value of each knob as the number the knob carries, in the unit
            the knob declares and without a conversion, and its result is the
            value of the target in the unit of the model, so a formula states
            its conversion itself. A derived target is set by its formula
            alone: it is no target of a knob and no key of `preinit`. The
            formulas are compiled and evaluated by the service, which checks
            that they read knobs of the panel when it starts
            (`sbmlsim.serve.runner.ModelRegistry.of`), and a renderer never
            evaluates one: this module is pure data and has no parser.
        dosing: the dosing protocols, a dose of a knob repeated at the
            interval of another knob, see `PanelDosing`; at most one per
            target.
        uncertainty: the uncertainty of the parameters of the model, which the
            panel draws as a band around its curves, see `PanelUncertainty`;
            `None` for a panel of the curves alone.
        changes: the changes of the simulation at their times, in their order,
            at most `MAX_CHANGES`, e.g. the changes of a simulation of an
            experiment, see `LiveFigure`; two changes of one target at one
            time are no declaration of one value and are refused, see
            `_check_changes`. The changes of one time are applied together,
            and a simulation of changes has no dosing protocol.
        output: what the simulation outputs, see the module of
            `sbmlsim.serve.runner`: `grid`, the `points + 1` times from `start`
            to `end`, `times`, the exact output times `times`, or `steps`, the
            steps of the integrator. A simulation of the output `grid` without
            changes delivers every time of the grid once, the state after a
            dose at its time; every other simulation outputs its times exactly
            as sbmlsim simulates them (the grid with the times of its changes
            for `grid`), a time of a change after the start as two rows, the
            state before the change and the state after it, and the steps of
            the integrator an event of the model as two rows as well.
        times: the output times of the output `times`, ascending, within the
            simulation, in the time unit of the model, at most
            `MAX_OUTPUT_TIMES`; none for another output.
        steady_state: the steady state the simulation starts from, see
            `PanelSteadyState`; `None` for a simulation which starts from the
            initial state of its pre-initialization.
        time_shift: the shift added to the time of the result, in the time
            unit of the model, e.g. `-1440` for a simulation of a day of run in
            before its dose, as `sbmlsim.simulation.Simulation.time_shift`:
            `start`, `end`, `times` and the times of the changes stay in the
            time of the simulation, and only the delivered time moves, shifted
            in the time unit of the model and then converted into `x_unit`.
        seed: the seed of the draws of distrib in the initial assignments of
            the model, an integer in `[0, MAX_SEED]`, which a panel of a model
            with draws needs; `None` without. A run of a panel is a scan
            (`sbmlsim.simulation.Scan.seed`): the point of the flat index `i`
            of its grid and its draws of the uncertainty, or the patient `i`
            of a population, draws from `child_seed(seed, i)` of
            sbmlsim-core, the point 0 from the seed itself, so a request draws
            the same values in every run. The draws of a point follow its
            position in the run and not the values of its knobs: a state of
            the knobs run alone draws other values than the same state in a
            grid, and a point of a band other values than its curve and than
            the same point in a band of another number of draws. It is neither the seed
            of the uncertainty (`PanelUncertainty.seed`) nor the one of a
            population (`PanelPopulation.seed`), which draw the parameters and
            the scores of the patients.
    """

    model_config = _CONFIG

    variant: _Text | None = None
    start: float = Field(default=0.0, ge=-MAX_END, allow_inf_nan=False)
    end: float = Field(gt=0.0, le=MAX_END)
    points: int = Field(default=200, ge=2, le=MAX_POINTS)
    x_unit: _Text | None = None
    preinit: Mapping[str, _Number] = {}
    derived: Mapping[str, str] = {}
    dosing: tuple[PanelDosing, ...] = ()
    uncertainty: PanelUncertainty | None = None
    changes: tuple[PanelChange, ...] = Field(default=(), max_length=MAX_CHANGES)
    output: Literal["grid", "times", "steps"] = "grid"
    times: tuple[_Number, ...] = Field(default=(), max_length=MAX_OUTPUT_TIMES)
    steady_state: PanelSteadyState | None = None
    time_shift: _Number = 0.0
    # a panel without a seed has the payload of before the seed
    seed: int | None = Field(
        default=None, ge=0, le=MAX_SEED, exclude_if=lambda seed: seed is None
    )

    @model_validator(mode="after")
    def _check_output(self) -> Self:
        """Check the output of the simulation and that its changes need no dosing.

        Raises:
            ValueError: for the output `times` without times, for times of
                another output, for times which are not ascending or lie
                outside of the simulation, and for a simulation of changes and
                of a dosing protocol.
        """
        if self.output == "times" and not self.times:
            raise ValueError("A simulation of the output 'times' needs its times.")
        if self.output != "times" and self.times:
            raise ValueError(
                f"A simulation of the output '{self.output}' has no times; the "
                f"output 'times' has."
            )
        if any(b < a for a, b in itertools.pairwise(self.times)):
            raise ValueError("The output times of a simulation are ascending.")
        if self.times and not (
            self.start <= self.times[0] and self.times[-1] <= self.end
        ):
            raise ValueError(
                f"The output times of a simulation lie within its start {self.start} "
                f"and its end {self.end}."
            )
        if self.changes and self.dosing:
            raise ValueError(
                "A simulation of changes has no dosing protocol: a dose and a "
                "change of one time would be no declaration of one value."
            )
        return self

    @model_validator(mode="after")
    def _check_changes(self) -> Self:
        """Check the interval and the changes of the simulation.

        Raises:
            ValueError: for a `start` which is not below `end`, naming the
                change, for a change outside of the simulation, and naming the
                target and the time, for two changes of one target at one
                time which one state of the knobs runs both of, which two
                changes of different values of one knob are not
                (`PanelChange.excludes`).
        """
        if not self.start < self.end:
            raise ValueError(
                f"A simulation of a panel needs start < end, not start={self.start} "
                f"and end={self.end}."
            )
        seen: dict[tuple[float, str], list[PanelChange]] = {}
        for change in self.changes:
            if not self.start <= change.time <= self.end:
                raise ValueError(
                    f"The change of '{change.target}' at {change.time} lies outside "
                    f"of the simulation from {self.start} to {self.end}."
                )
            same = seen.setdefault((change.time, change.target), [])
            if any(not change.excludes(other) for other in same):
                raise ValueError(
                    f"The simulation changes '{change.target}' twice at the time "
                    f"{change.time} in one state of its knobs; a change sets one "
                    f"value, and two changes of one target and time belong to "
                    f"different values of a knob (`PanelChange.at`)."
                )
            same.append(change)
        return self

    @model_validator(mode="after")
    def _check_derived(self) -> Self:
        """Check the derived targets of the simulation.

        Raises:
            ValueError: naming the target, for a derived target which is no
                `SId`, for one which is a key of `preinit`, which would set it
                twice, and for a formula which is empty.
        """
        for target, formula in self.derived.items():
            if _SID.fullmatch(target) is None:
                raise ValueError(
                    f"The derived target '{target}' is no SId: a derived target is "
                    f"an entity of the model, a letter or '_' and then letters, "
                    f"digits and '_'."
                )
            if target in self.preinit:
                raise ValueError(
                    f"The derived target '{target}' is set by the pre-initialization "
                    f"of the simulation as well; a derived target is set by its "
                    f"formula alone."
                )
            if not formula.strip():
                raise ValueError(f"The derived target '{target}' needs its formula.")
        targets = [dosing.target for dosing in self.dosing]
        twice = sorted({target for target in targets if targets.count(target) > 1})
        if twice:
            raise ValueError(
                f"The targets {twice} are dosed by more than one dosing protocol."
            )
        return self


class PanelBand(BaseModel):
    """A reference band of the value axis of a panel, e.g. a therapeutic range.

    A renderer shades the band across the plot at its range of values,
    beneath the curves and the study data, with its label inside the band,
    and keeps it within the frame of the value axis; it is no curve and no
    entry of the legend. The values are in the unit the curves of the panel
    are delivered in, which they then share, as the limits of the value axis
    (`Panel.y_min`, `Panel.y_max`), see `Panel._check_limits`.

    Attributes:
        low: the lower end of the band, a finite number below `high`.
        high: the upper end of the band, a finite number.
        label: the label of the band, e.g. `"Therapeutic range"`.
    """

    model_config = _CONFIG

    low: _Number
    high: _Number
    label: _Text

    @model_validator(mode="after")
    def _check_range(self) -> Self:
        """Check that the band is a range of values.

        Raises:
            ValueError: naming the band, for a `low` which is not below `high`.
        """
        if self.low >= self.high:
            raise ValueError(
                f"The band '{self.label}' needs low < high, not low={self.low} "
                f"and high={self.high}."
            )
        return self


class Panel(BaseModel):
    """The interactive panel of a model, see the module.

    Attributes:
        id: the id of the panel, the one a request names.
        title: the title of the panel.
        subtitle: the question the panel answers, shown below the title. It is
            text which does not follow the knobs, so it names no value a knob
            of the panel moves (the dose, the body weight or the renal function
            the panel starts at): the knob shows its value and follows a
            reader, a subtitle naming it would keep naming the start after the
            knob moved on.
        x_label: the label of the time axis without its unit, which a renderer
            appends (the unit of `PanelSimulation.x_unit`), `"time"` by default.
        y_label: the label of the value axis, e.g. `"plasma concentration"`;
            empty for a panel whose renderer names that axis after its curves,
            which is what every panel does today. The unit is no part of it: a
            renderer appends the unit its curves share.
        knobs: the knobs of the panel, in the order they are shown; they are
            the axes of the grid a request runs, so there are at most
            `MAX_KNOBS` of them, the knobs one request drives.
        curves: the curves of the panel, in the order they are drawn; at most
            `MAX_CURVES`. They share one value axis and declare one scale of
            it, see `_check_scales`.
        data: the study data of the panel, drawn under its curves; several
            series may belong under one curve, e.g. two studies, and their
            ids are distinct whether they do or not. A series which names a
            curve names one of `curves`, see `_check_curves`, and one which
            names the state it was measured under names choices of the knobs
            of the panel, see `_check_data_at`.
        simulation: the simulation the panel runs.
        y_min: the lower limit of the value axis, in the unit the curves of
            the panel are delivered in, which they then share; `None` leaves
            it to the renderer, which fits the axis to the curves. A fixed
            axis keeps two settings of the knobs comparable.
        y_max: the upper limit of the value axis, as `y_min`; both are
            positive on a panel whose curves declare the `log` scale.
        x_max: the upper limit of the time axis, in the unit it is delivered
            in (`PanelSimulation.x_unit`, the time unit of the model without),
            at most the end of the simulation; `None` is the end.
        bands: the reference bands of the value axis (`PanelBand`), at most
            `MAX_BANDS`, in the unit the curves of the panel are delivered in,
            as `y_min` and `y_max` and within them where they are declared; a
            renderer keeps every band within the frame of the value axis.
        pk: whether the panel states the pharmacokinetic parameters of its
            curves in a table under the figure: the peak and its time, the
            area under the curve over the window and the half-life of the
            terminal phase, read off the curves of the state the knobs are at
            (a non-compartmental analysis of what is drawn, no fit and no
            model). It is a statement about the curves of the panel and not
            about its model: a panel of concentrations declares it, a panel of
            an amount in the urine or of a pressure does not.
    """

    model_config = _CONFIG

    id: _Text
    title: _Text
    subtitle: str = ""
    x_label: _Text = "time"
    y_label: str = ""
    y_min: float | None = Field(default=None, allow_inf_nan=False)
    y_max: float | None = Field(default=None, allow_inf_nan=False)
    x_max: float | None = Field(default=None, allow_inf_nan=False)
    bands: tuple[PanelBand, ...] = Field(default=(), max_length=MAX_BANDS)
    pk: bool = False
    knobs: tuple[Knob, ...] = Field(default=(), max_length=MAX_KNOBS)
    curves: tuple[PanelCurve, ...] = Field(max_length=MAX_CURVES)
    data: tuple[PanelData, ...] = ()
    simulation: PanelSimulation

    @model_validator(mode="after")
    def _check_optional(self) -> Self:
        """Check that no knob of the panel is optional.

        Raises:
            ValueError: see `_check_not_optional`.
        """
        _check_not_optional(f"the panel '{self.id}'", self.knobs)
        return self

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Check that the knobs, the curves and the data have distinct ids.

        Raises:
            ValueError: naming the ids which are declared twice.
        """
        parts: tuple[tuple[str, list[str]], ...] = (
            ("knobs", [knob.id for knob in self.knobs]),
            ("curves", [curve.id for curve in self.curves]),
            ("data", [data.id for data in self.data]),
        )
        for kind, ids in parts:
            twice = sorted({id_ for id_ in ids if ids.count(id_) > 1})
            if twice:
                raise ValueError(
                    f"The {kind} of the panel '{self.id}' declare {twice} twice; "
                    "an id is the key of its values in a result."
                )
        return self

    @model_validator(mode="after")
    def _check_steps(self) -> Self:
        """Check that a panel of the steps of the integrator draws no band.

        The steps of the integrator are times of their own for every run, so
        the draws of a band, runs of other parameters, share no times a band
        is the percentiles at; a request of a grid over such a panel is
        refused where it is read (`sbmlsim.serve.runner.check_knobs`).

        Raises:
            ValueError: naming the panel, for a simulation of the output
                `steps` with an uncertainty.
        """
        simulation = self.simulation
        if simulation.output == "steps" and simulation.uncertainty is not None:
            raise ValueError(
                f"The panel '{self.id}' outputs the steps of the integrator and "
                f"draws the band of an uncertainty, whose draws share no times; "
                f"a band is drawn over the output 'grid' or 'times'."
            )
        return self

    @model_validator(mode="after")
    def _check_targets(self) -> Self:
        """Check that no derived target is the target of a knob.

        A derived target (`PanelSimulation.derived`) is set by its formula
        alone, so a knob which set it as well would be overwritten by the
        formula, or the formula by the knob, which is no declaration of the
        value the target takes.

        Raises:
            ValueError: naming the panel, the target and the knob, for a
                derived target which a knob of the panel sets.
        """
        for knob in self.knobs:
            if knob.target is not None and knob.target in self.simulation.derived:
                raise ValueError(
                    f"The derived target '{knob.target}' of the panel '{self.id}' is "
                    f"the target of its knob '{knob.id}' as well; a derived target "
                    f"is set by its formula alone."
                )
        return self

    @model_validator(mode="after")
    def _check_dosing(self) -> Self:
        """Check that a dosing protocol reads knobs of the panel.

        Raises:
            ValueError: naming the panel and the knob, for a knob of a dosing
                which the panel does not declare, for a knob of the dose whose
                target is not the target of the dosing (the first dose is the
                value of that knob on its target), and for a knob of the
                interval or of the duration with a target or a negative value.
        """
        knobs = {knob.id: knob for knob in self.knobs}
        for dosing in self.simulation.dosing:
            for role, knob_id in (
                ("dose", dosing.dose),
                ("interval", dosing.interval),
                ("duration", dosing.duration),
            ):
                if knob_id is None:
                    continue
                knob = knobs.get(knob_id)
                if knob is None:
                    raise ValueError(
                        f"The {role} of the dosing of '{dosing.target}' of the panel "
                        f"'{self.id}' is the knob '{knob_id}', which the panel does "
                        f"not declare; its knobs are {sorted(knobs)}."
                    )
                if role == "dose":
                    if knob.target != dosing.target:
                        raise ValueError(
                            f"The knob '{knob_id}' of the dose of the dosing of "
                            f"'{dosing.target}' of the panel '{self.id}' sets "
                            f"'{knob.target}'; it sets the target of the dosing, "
                            f"whose first dose it is."
                        )
                    continue
                if knob.target is not None:
                    raise ValueError(
                        f"The knob '{knob_id}' of the {role} of the dosing of "
                        f"'{dosing.target}' of the panel '{self.id}' sets "
                        f"'{knob.target}'; a knob of a time of a dosing sets nothing."
                    )
                lowest = (
                    min(choice.value for choice in knob.choices)
                    if knob.kind == "choice"
                    else knob.min
                )
                if lowest is not None and lowest < 0:
                    raise ValueError(
                        f"The knob '{knob_id}' of the {role} of the dosing of "
                        f"'{dosing.target}' of the panel '{self.id}' takes the "
                        f"negative value {lowest}; a time of a dosing is not "
                        f"negative."
                    )
        return self

    @model_validator(mode="after")
    def _check_curves(self) -> Self:
        """Check that every series which names a curve names a declared one.

        The `curve` of a series is a reference to a curve of the panel, whose
        unit the series is delivered in (`series_unit`): a value which is no
        curve of the panel, e.g. a typo or a curve which was renamed, would be
        delivered in the unit of its own dataset under a curve of another unit,
        which is why it is refused here and not read as the default.

        A series which declares no `curve` belongs under the curve of its own
        `id` (`PanelData.curve_id`) and may have none, which is a series of a
        panel which draws no curve of it.

        Raises:
            ValueError: naming the series, the curve it names and the curves
                the panel declares, for a `curve` which is none of them.
        """
        declared = sorted(curve.id for curve in self.curves)
        for data in self.data:
            if data.curve is not None and data.curve not in declared:
                raise ValueError(
                    f"The series '{data.id}' of the panel '{self.id}' belongs "
                    f"under the curve '{data.curve}', which the panel does not "
                    f"declare; its curves are {declared}."
                )
        return self

    @model_validator(mode="after")
    def _check_scales(self) -> Self:
        """Check that the curves of the panel declare one scale.

        The curves of a panel share one value axis, which a renderer opens on
        the scale they declare (`PanelCurve.scale`): curves which declare
        different scales declare no scale of that axis at all, which is why
        they are refused here and not settled by the order of the curves.

        Raises:
            ValueError: naming the panel and the curves of every scale, for
                curves which declare more than one.
        """
        scales: dict[str, list[str]] = {}
        for curve in self.curves:
            scales.setdefault(curve.scale, []).append(curve.id)
        if len(scales) > 1:
            named = "; ".join(
                f"{scale}: {ids}" for scale, ids in sorted(scales.items())
            )
            raise ValueError(
                f"The curves of the panel '{self.id}' declare different scales "
                f"({named}); they share one value axis, so they declare one."
            )
        return self

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        """Check the limits of the axes of the panel.

        The units the limits and the bands are in are resolved where the
        model is, see `sbmlsim.serve.runner.PanelRunner.units`, which refuses
        y limits and bands of curves of different units and an `x_max` past
        the end of the simulation.

        Raises:
            ValueError: naming the panel and the limits, for a `y_min` which
                is not below `y_max`, for a y limit or an end of a band which
                is not positive on a value axis of the `log` scale, for a y
                limit or a band of a panel without curves, whose value axis has
                no unit a limit could be in, for a band outside a declared y
                limit, and for an `x_max` which is not positive.
        """
        if not self.curves and (self.y_min is not None or self.y_max is not None):
            raise ValueError(
                f"The panel '{self.id}' limits its value axis but draws no curve; "
                f"a limit of the value axis is in the unit its curves are "
                f"delivered in."
            )
        if not self.curves and self.bands:
            raise ValueError(
                f"The panel '{self.id}' declares bands of its value axis but draws "
                f"no curve; a band is in the unit its curves are delivered in."
            )
        if (
            self.y_min is not None
            and self.y_max is not None
            and self.y_min >= self.y_max
        ):
            raise ValueError(
                f"The panel '{self.id}' needs y_min < y_max, not "
                f"y_min={self.y_min} and y_max={self.y_max}."
            )
        if any(curve.scale == "log" for curve in self.curves):
            limits = {"y_min": self.y_min, "y_max": self.y_max}
            for name, limit in limits.items():
                if limit is not None and limit <= 0.0:
                    raise ValueError(
                        f"The {name}={limit} of the panel '{self.id}' is not "
                        f"positive, which a value axis of the 'log' scale needs."
                    )
            for band in self.bands:
                if band.low <= 0.0:
                    raise ValueError(
                        f"The band '{band.label}' of the panel '{self.id}' starts "
                        f"at low={band.low}, which is not positive, which a value "
                        f"axis of the 'log' scale needs."
                    )
        for band in self.bands:
            if (self.y_min is not None and band.low < self.y_min) or (
                self.y_max is not None and band.high > self.y_max
            ):
                raise ValueError(
                    f"The band '{band.label}' of the panel '{self.id}' from "
                    f"{band.low} to {band.high} lies outside its value axis from "
                    f"y_min={self.y_min} to y_max={self.y_max}; a renderer keeps "
                    f"a band within the frame, which the limits fix."
                )
        if self.x_max is not None and self.x_max <= 0.0:
            raise ValueError(
                f"The x_max={self.x_max} of the panel '{self.id}' is not "
                f"positive; the time axis starts at 0."
            )
        return self

    @model_validator(mode="after")
    def _check_data_at(self) -> Self:
        """Check the knob state every series of the study data was measured at.

        The `at` of a series (`PanelData.at`) is the state of the knobs it was
        measured under, and a renderer draws the series only while the knobs
        are at it: a key which is no knob of the panel and a value which is no
        choice of its knob are therefore a series which is drawn nowhere,
        which is why they are refused here.

        A knob of the kind `range` without stops is no condition either: a
        condition is one of a set of conditions and not a point of a
        continuum, and a reader who slides a range knob past the one point of
        its grid which matches would see the series come and go. A panel which
        conditions on a continuous input declares that knob as a `choice` knob
        or gives the range knob named stops (`Knob.choices`), and the value of
        the condition is then one of its stops, which a reader selects.

        Raises:
            ValueError: naming the series, the knob and what the panel
                declares, for a key which is no knob of the panel, for a knob
                of the kind `range` without stops and for a value which is
                none of the choices or the stops of its knob.
        """
        for data in self.data:
            self._check_state(f"The series '{data.id}'", "was measured at", data.at)
        return self

    @model_validator(mode="after")
    def _check_changes(self) -> Self:
        """Check the knob state every change of the simulation belongs to.

        The `at` of a change (`PanelChange.at`) is the state of the knobs whose
        simulation runs it, which is checked as the state of a series of the
        study data is, see `_check_data_at`.

        Raises:
            ValueError: naming the change, the knob and what the panel
                declares, for a key which is no knob of the panel, for a knob
                of the kind `range` without stops and for a value which is
                none of the choices or the stops of its knob.
        """
        for change in self.simulation.changes:
            self._check_state(
                f"The change of '{change.target}' at {change.time}",
                "belongs to",
                change.at,
            )
        return self

    def _check_state(
        self, what: str, verb: str, at: Mapping[str, float] | None
    ) -> None:
        """Check a state of the knobs of the panel, see `_check_data_at`.

        Args:
            what: the part of the state, which a problem names, e.g. `The
                series 'x'`.
            verb: how the part relates to its state, e.g. `was measured at`.
            at: the state, by the id of the knob and the value it takes.

        Raises:
            ValueError: see `_check_data_at`.
        """
        knobs = {knob.id: knob for knob in self.knobs}
        for knob_id, value in (at or {}).items():
            knob = knobs.get(knob_id)
            if knob is None:
                raise ValueError(
                    f"{what} of the panel '{self.id}' {verb} the knob "
                    f"'{knob_id}', which the panel does not declare; its knobs "
                    f"are {sorted(knobs)}."
                )
            if not knob.choices:
                raise ValueError(
                    f"{what} of the panel '{self.id}' {verb} the knob "
                    f"'{knob_id}', which is a knob of the kind '{knob.kind}' "
                    f"without stops; a condition is one of a set of conditions, "
                    f"so a knob of a state is a knob of the kind 'choice' or a "
                    f"range knob with named stops."
                )
            choices = [choice.value for choice in knob.choices]
            if value not in choices:
                named = "choices" if knob.kind == "choice" else "stops"
                raise ValueError(
                    f"{what} of the panel '{self.id}' {verb} {value} of the "
                    f"knob '{knob_id}', which is none of its {named} {choices}."
                )

    def curve_of(self, data: PanelData) -> PanelCurve | None:
        """Get the curve a series of the study data belongs under.

        Args:
            data: the declaration of the series, one of `data`.

        Returns:
            The curve of `PanelData.curve_id`, which is a curve of the panel
            whenever `PanelData.curve` is set (`_check_curves`), `None` for a
            series whose own `id` is no curve of the panel, which the panel
            gives no unit at all.
        """
        wanted = data.curve_id
        return next((curve for curve in self.curves if curve.id == wanted), None)

    def series_unit(self, data: PanelData) -> str | None:
        """Get the unit a series of the study data declares.

        It is the one place the declared unit of a series lives, so the study
        data of a panel and the curve it is drawn under are delivered in one
        unit, see `sbmlsim.serve.data`.

        Args:
            data: the declaration of the series, one of `data`.

        Returns:
            The unit the series declares, else the unit of the curve it belongs
            under (`curve_of`), `None` for a series whose curve declares no
            unit, which is the unit the model gives that curve, and for one
            whose own `id` is no curve of the panel, which is delivered in the
            unit of its dataset.
        """
        if data.unit is not None:
            return data.unit
        curve = self.curve_of(data)
        return curve.unit if curve is not None else None


def panel_payload(panel: Panel) -> dict[str, Any]:
    """Get the `panel/2` payload of a panel, the shape a renderer sees.

    Args:
        panel: the panel.

    Returns:
        The payload: its `contract`, the texts and the limits of the axes of
        the `panel`, its knobs as the `axes` of the grid, its `curves`, its
        `data`, its reference `bands`, its `simulation` and the `limits` of a
        request. Plain JSON values only, no object of this package, see
        `panel_from_payload`.
    """
    return {
        "contract": CONTRACT,
        "panel": {
            "id": panel.id,
            "title": panel.title,
            "subtitle": panel.subtitle,
            "x_label": panel.x_label,
            "y_label": panel.y_label,
            "y_min": panel.y_min,
            "y_max": panel.y_max,
            "x_max": panel.x_max,
            "pk": panel.pk,
        },
        "axes": [knob.model_dump(mode="json") for knob in panel.knobs],
        "curves": [curve.model_dump(mode="json") for curve in panel.curves],
        "data": [data.model_dump(mode="json") for data in panel.data],
        "bands": [band.model_dump(mode="json") for band in panel.bands],
        "simulation": panel.simulation.model_dump(mode="json"),
        "limits": {
            "end": MAX_END,
            "points": MAX_POINTS,
            "knobs": MAX_KNOBS,
            "grid": MAX_GRID,
            "curves": MAX_CURVES,
        },
    }


def panel_from_payload(payload: Mapping[str, Any]) -> Panel:
    """Read the panel of a `panel/2` payload, the inverse of `panel_payload`.

    The `limits` of a payload are the ones of the package which wrote it and
    are not read back.

    Args:
        payload: the payload.

    Returns:
        The panel.

    Raises:
        ContractError: for a payload of another contract version.
        pydantic.ValidationError: for a payload which declares no panel,
            naming the field which is wrong or unknown.
    """
    contract = payload.get("contract")
    if contract != CONTRACT:
        raise ContractError(
            f"The payload is of the contract {contract!r} and not of {CONTRACT!r}."
        )
    return Panel.model_validate(
        {
            **dict(payload.get("panel") or {}),
            "knobs": list(payload.get("axes") or ()),
            "curves": list(payload.get("curves") or ()),
            "data": list(payload.get("data") or ()),
            "bands": list(payload.get("bands") or ()),
            "simulation": dict(payload.get("simulation") or {}),
        }
    )


@functools.cache
def _colour_maps() -> tuple[str, ...]:
    """Get the names of the colour maps of the renderer, in their order.

    They are `COLOR_SCALES` of the bindings of sbmlsim-core, read once on the
    first check of a `ColorScaleSpec` (the one import of sbmlsim of the
    module, `sbmlsim.engine`, which imports the standard library only), so a
    map is a map the renderer draws and no copied list.

    Returns:
        The names, every map in lower case and reversed as `<name>_r`.
    """
    from sbmlsim.engine import import_core

    return tuple(import_core().COLOR_SCALES)


class ColorScaleSpec(BaseModel):
    """The colour scale of a map, the `ColorScale` of the spec `figure/1`.

    Its fields are the ones of a colour scale of the renderer of sbmlsim-core,
    so a renderer of a map hands it to the `polygons` element of the spec and
    to the colour bar beside it as it is: the colour map `name` (a colour map
    of matplotlib in lower case, e.g. `viridis`) or its `stops`, the ends `low`
    and `high`, a diverging `center`, a logarithmic scale (`log`), the exponent
    of a power scale (`gamma`) and the part of the map the ends take (`start`,
    `end`). A scale without a map is `viridis`.

    Attributes:
        name: the name of the colour map, `None` for a map of `stops`.
        stops: the colour map as pairs of a position from 0 to 1 and a colour
            (`#rrggbb` or a name of matplotlib), empty for a named map.
        low: the value of the lower end, `None` for the smallest finite value
            the map shows (positive on a log scale): a renderer takes it over
            the zones and the times of the simulation, see `MapReadout`.
        high: the value of the upper end, `None` for the largest finite value;
            it may equal `low`, a readout of one value, whose polygons take the
            middle colour of the part of the map.
        center: the value at the middle of a diverging map, `None` without.
        log: whether the scale is logarithmic; its ends are positive then.
        gamma: the exponent of a power scale, `None` for a linear one.
        start: the part of the colour map `low` takes, from 0 to 1.
        end: the part of the colour map `high` takes, above `start`.
    """

    model_config = _CONFIG

    name: _Text | None = None
    stops: tuple[tuple[_Number, _Text], ...] = ()
    low: _Number | None = None
    high: _Number | None = None
    center: _Number | None = None
    log: bool = False
    gamma: float | None = Field(default=None, gt=0.0, allow_inf_nan=False)
    start: float = Field(default=0.0, ge=0.0, le=1.0)
    end: float = Field(default=1.0, ge=0.0, le=1.0)

    @field_validator("name")
    @classmethod
    def _check_name(cls, name: str | None) -> str | None:
        """Check that the name is a colour map of the renderer of sbmlsim-core.

        The maps are `COLOR_SCALES` of the bindings (`_colour_maps`), so the
        names are the ones of the renderer which draws them. A name in another
        case is no map either, the error suggests the name in lower case where
        that is one.

        Raises:
            ValueError: naming the name and the maps, for a name which is no
                colour map of the renderer.
        """
        if name is None:
            return name
        maps = _colour_maps()
        if name in maps:
            return name
        hint = f" Did you mean '{name.lower()}'?" if name.lower() in maps else ""
        bases = ", ".join(repr(one) for one in maps if not one.endswith("_r"))
        raise ValueError(
            f"The colour map '{name}' is no colour map of the renderer of "
            f"sbmlsim-core.{hint} The colour maps are {bases}, each of them "
            f"also reversed as '<name>_r'."
        )

    @model_validator(mode="before")
    @classmethod
    def _default_map(cls, data: Any) -> Any:
        """Give a scale without a map the map `viridis`."""
        if isinstance(data, Mapping) and not data.get("name") and not data.get("stops"):
            return {**data, "name": "viridis"}
        return data

    @model_validator(mode="after")
    def _check_scale(self) -> Self:
        """Check the map, the ends and the parts of the scale.

        Raises:
            ValueError: for a scale of a name and stops, for fewer than two
                stops, for ends of which `high` is below `low`, for an end
                which is not positive on a log scale and for a `start` which
                is not below `end`.
        """
        if self.name is not None and self.stops:
            raise ValueError(
                f"A colour scale has the map '{self.name}' or stops, not both."
            )
        if self.stops and len(self.stops) < 2:
            raise ValueError("A colour map of stops needs two stops at least.")
        if self.low is not None and self.high is not None and self.high < self.low:
            raise ValueError(
                f"A colour scale needs low <= high, not low={self.low} and "
                f"high={self.high}."
            )
        if self.log:
            for end in ("low", "high"):
                value = getattr(self, end)
                if value is not None and value <= 0.0:
                    raise ValueError(
                        f"The {end}={value} of a logarithmic colour scale is not "
                        f"positive."
                    )
        if not self.start < self.end:
            raise ValueError(
                f"A colour scale needs start < end, not start={self.start} and "
                f"end={self.end}."
            )
        return self

    def arguments(self) -> dict[str, Any]:
        """Get the keyword arguments of `ChartPlot.polygons` of the scale.

        So a static figure draws a map in the very scale of its readout,
        `plot.polygons(rings, values, ids=ids, **scale.arguments())`, which
        the renderer of a page draws from the payload of the map.

        Returns:
            The colour map as `scale` and the other fields by their name; an
            end which is `None` is left out, so the polygons take the range of
            their values.
        """
        arguments: dict[str, Any] = {
            "scale": self.name if self.name is not None else list(self.stops),
            "log": self.log,
            "start": self.start,
            "end": self.end,
        }
        for name in ("low", "high", "center", "gamma"):
            value = getattr(self, name)
            if value is not None:
                arguments[name] = value
        return arguments


#: a point of a geometry, `(x, y)` in the coordinates of the geometry
type _Point = tuple[_Number, _Number]
#: a ring of a geometry, at least 3 points, closed implicitly
type _Ring = Annotated[tuple[_Point, ...], Field(min_length=3)]


class MapMark(BaseModel):
    """A mark of a geometry: a point drawn over the map, e.g. a portal triad.

    Attributes:
        x: the x of the mark, in the coordinates of the geometry.
        y: the y of the mark.
        label: the label of the mark, e.g. `"portal triad"`; none without.
    """

    model_config = _CONFIG

    x: _Number
    y: _Number
    label: str = ""


class MapGeometry(BaseModel):
    """The geometry of a map: the polygons a readout colours, e.g. the zones of a lobule.

    Attributes:
        rings: the rings of every polygon, in the order of `ids`: each polygon
            one or more rings (a ring inside another one is a hole, the
            even-odd rule of the renderer), each ring at least 3 `(x, y)`
            points in the coordinates of the geometry.
        ids: the id of every polygon, distinct, e.g. the zones `z1` to `z20`;
            at most `MAX_POLYGONS`.
        outline: closed rings drawn as lines over the polygons, e.g. the
            hexagon of a lobule; none without.
        marks: points drawn over the polygons, e.g. the portal triads and the
            central vein; none without.
    """

    model_config = _CONFIG

    rings: tuple[Annotated[tuple[_Ring, ...], Field(min_length=1)], ...] = Field(
        min_length=1, max_length=MAX_POLYGONS
    )
    ids: tuple[_Text, ...]
    outline: tuple[_Ring, ...] = ()
    marks: tuple[MapMark, ...] = ()

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Check that every polygon has one id and no id is given twice.

        Raises:
            ValueError: naming both numbers, for a number of ids which is not
                the number of polygons, and naming the ids, for an id given
                twice.
        """
        if len(self.ids) != len(self.rings):
            raise ValueError(
                f"The geometry of a map has {len(self.ids)} ids for "
                f"{len(self.rings)} polygons; every polygon has one id."
            )
        twice = sorted({one for one in self.ids if self.ids.count(one) > 1})
        if twice:
            raise ValueError(
                f"The geometry of a map names the polygons {twice} twice; an id "
                f"names one polygon."
            )
        return self


class MapReadout(BaseModel):
    """A readout of a map panel: one map, its polygons coloured by a quantity.

    Attributes:
        id: the id of the readout, distinct within its panel.
        label: the readout as it is shown, the label of its colour bar, e.g.
            `"ATP"`.
        unit: the unit its values are delivered and coloured in, the unit the
            model gives its targets without.
        targets: one selection of the model per polygon, in the order of the
            ids of the geometry, e.g. the ATP of zone 1 to 20; a target is the
            curve of its polygon in a run of the panel.
        scale: the colour scale of the map, in the unit its values are
            delivered in (the converted unit of a readout of a `conversion`);
            `None` is `viridis` from the smallest to the largest value of the
            readout over the polygons and the times of the simulation, which a
            renderer takes from the run it draws.
        conversion: the linear conversion of the values of every target, e.g.
            the living fraction of a zone as the percent of dead cells,
            `LinearConversion(factor=-100, offset=100)` of the unit `"%"`, see
            `LinearConversion`; a readout of a conversion declares its `unit`,
            the one of the converted values, which its colour bar, its scale
            and the curves of a zone of its targets are in (`MapPanel`).
            `None` delivers the values in `unit` as they convert.
    """

    model_config = _CONFIG

    id: _Text
    label: _Text
    unit: _Text | None = None
    targets: tuple[_Text, ...] = Field(min_length=1)
    scale: ColorScaleSpec | None = None
    conversion: LinearConversion | None = None

    @model_validator(mode="after")
    def _check_conversion(self) -> Self:
        """Check that a readout of a conversion declares the unit it delivers.

        Raises:
            ValueError: naming the readout, for a conversion without a `unit`.
        """
        if self.conversion is not None and self.unit is None:
            raise ValueError(
                f"The readout '{self.id}' converts its values and declares no "
                f"unit; a converted readout declares the unit its values are "
                f"delivered in."
            )
        return self

    def curve(self, target: str) -> PanelCurve:
        """Get the curve of one of the targets in a run of its map panel.

        Args:
            target: one of `targets`.

        Returns:
            The curve of the target, of the label, the unit and the conversion
            of the readout.
        """
        return PanelCurve(
            id=target, label=self.label, unit=self.unit, conversion=self.conversion
        )


def _conversion_text(conversion: LinearConversion | None) -> str:
    """Get the text of a conversion, which a problem names."""
    if conversion is None:
        return "none"
    return (
        f"{conversion.factor!r} * value + {conversion.offset!r} "
        f"(of the unit {conversion.unit!r})"
    )


#: the placeholders of a template of the curves of a zone, see `MapPanel`
ZONE_TARGET: Final = "{target}"
ZONE_ID: Final = "{zone}"
ZONE_READOUT: Final = "{readout}"


class MapPanel(BaseModel):
    """A map panel of a model: the polygons of a geometry coloured by readouts over time.

    The panel shows one map per readout side by side, all of one geometry, and
    one time slider which they share: at a time of the slider, the polygon `k`
    of a readout takes the colour of its value, the value of its target
    `targets[k]` at that time in the run of the panel. A reader sets the knobs,
    which run the simulation as a panel does, and plays the time.

    A click on a polygon selects its zone and shows the time courses of that
    zone: the curves of `curves_of_zone`, which are templates filled in for
    every readout with the target of the readout in the clicked polygon, see
    `zone_curves`. A run of a map panel is the run of the panel of its curves,
    `run_panel`, so the service and a renderer which simulates a panel itself
    run a map as they run any panel.

    Attributes:
        id: the id of the panel, distinct from every panel, map panel and live
            figure of its model, the one a page of the app names.
        title: the title of the panel.
        subtitle: the question the panel answers, shown below the title.
        geometry: the polygons the readouts colour.
        readouts: the readouts, one map each, in the order they are shown; at
            least one and at most `MAX_READOUTS`, of distinct ids.
        knobs: the knobs of the panel, as the knobs of a `Panel`, at most
            `MAX_KNOBS`; a map runs one state of them and no grid.
        simulation: the simulation the panel runs.
        time: the time the maps show first, in the unit the x of a run is
            delivered in (`PanelSimulation.x_unit`); `None` is the end of the
            simulation.
        curves_of_zone: the templates of the curves of a clicked zone: an id
            which contains `{target}`, filled in with the target of a readout
            in the zone, and a label which may contain `{readout}` and
            `{zone}`, the label of the readout and the id of the polygon; the
            unit of a template is the one it declares, else the unit of its
            readout, and a template which declares neither a unit nor a
            conversion and fills in the target itself is the curve of the
            readout, of its conversion (`MapReadout.conversion`), so the curves
            of a zone of a converted readout are in its converted unit. Every
            filled curve of every zone is a selection of the run of the panel,
            so a click shows what the run holds already.
    """

    model_config = _CONFIG

    id: _Text
    title: _Text
    subtitle: str = ""
    geometry: MapGeometry
    readouts: tuple[MapReadout, ...] = Field(min_length=1, max_length=MAX_READOUTS)
    knobs: tuple[Knob, ...] = Field(default=(), max_length=MAX_KNOBS)
    simulation: PanelSimulation
    time: float | None = Field(default=None, allow_inf_nan=False)
    curves_of_zone: tuple[PanelCurve, ...] = Field(default=(), max_length=MAX_CURVES)

    @model_validator(mode="after")
    def _check_map(self) -> Self:
        """Check the readouts, the templates and the knobs of the map.

        Raises:
            ValueError: naming the ids, for readouts, knobs or templates of
                one id; naming the readout and both numbers, for a readout
                whose targets are not one per polygon of the geometry; naming
                the template, for a template whose id has no `{target}`;
                naming the curve and both units, for one selection of the run
                in two units; for more selections than `MAX_MAP_CURVES`; naming
                the knob, for an optional knob (`_check_not_optional`); and the
                errors of the knobs and the simulation a `Panel` of them raises.
        """
        _check_not_optional(f"the map panel '{self.id}'", self.knobs)
        parts: tuple[tuple[str, list[str]], ...] = (
            ("readouts", [readout.id for readout in self.readouts]),
            ("knobs", [knob.id for knob in self.knobs]),
            ("curves of a zone", [curve.id for curve in self.curves_of_zone]),
        )
        for kind, ids in parts:
            twice = sorted({id_ for id_ in ids if ids.count(id_) > 1})
            if twice:
                raise ValueError(
                    f"The {kind} of the map panel '{self.id}' declare {twice} twice."
                )
        polygons = len(self.geometry.ids)
        for readout in self.readouts:
            if len(readout.targets) != polygons:
                raise ValueError(
                    f"The readout '{readout.id}' of the map panel '{self.id}' has "
                    f"{len(readout.targets)} targets for the {polygons} polygons of "
                    f"its geometry; a readout has one target per polygon, in the "
                    f"order of the ids of the geometry."
                )
        for curve in self.curves_of_zone:
            if ZONE_TARGET not in curve.id:
                raise ValueError(
                    f"The curve of a zone '{curve.id}' of the map panel '{self.id}' "
                    f"has no '{ZONE_TARGET}' in its id, which the target of a "
                    f"readout in the clicked zone fills in."
                )
        # the knobs and the simulation are those of a panel, whose checks of
        # the targets, the derived targets and the dosing apply alike
        Panel(
            id=self.id,
            title=self.title,
            knobs=self.knobs,
            curves=(),
            simulation=self.simulation,
        )
        units: dict[str, tuple[str | None, LinearConversion | None]] = {}
        for curve in self._curves():
            delivered = (curve.unit, curve.conversion)
            known = units.setdefault(curve.id, delivered)
            if known[0] != curve.unit:
                raise ValueError(
                    f"The map panel '{self.id}' reads '{curve.id}' in the units "
                    f"{known[0]!r} and {curve.unit!r}; a selection of its run is "
                    f"delivered in one unit."
                )
            if known != delivered:
                raise ValueError(
                    f"The map panel '{self.id}' reads '{curve.id}' converted as "
                    f"{_conversion_text(known[1])} and as "
                    f"{_conversion_text(curve.conversion)}; a selection of its run "
                    f"is delivered in one conversion."
                )
        if len(units) > MAX_MAP_CURVES:
            raise ValueError(
                f"The map panel '{self.id}' reads {len(units)} selections, more "
                f"than the {MAX_MAP_CURVES} of a run of a map (`MAX_MAP_CURVES`)."
            )
        return self

    def zone_curves(self, zone: str) -> tuple[PanelCurve, ...]:
        """Get the curves of a zone, the templates filled in for every readout.

        The one place a template is filled in, by plain replacement of its
        placeholders, which a renderer does alike: per readout and template,
        in their order, `{target}` of the id is the target of the readout in
        the zone, `{readout}` and `{zone}` of the label are the label of the
        readout and the id of the zone, and the unit is the one of the
        template, else the one of the readout; a template of neither a unit
        nor a conversion whose id is the target itself takes the conversion of
        the readout.

        Args:
            zone: the id of a polygon of the geometry.

        Returns:
            The curves, each once.

        Raises:
            KeyError: naming the zone, for an id which is no polygon.
            ValueError: naming the template and the readout, for a template
                without a unit which fills in another selection than the target
                of a converted readout, whose unit is the one of its converted
                values.
        """
        if zone not in self.geometry.ids:
            raise KeyError(f"'{zone}' is no polygon of the map panel '{self.id}'.")
        k = self.geometry.ids.index(zone)
        curves: dict[str, PanelCurve] = {}
        for readout in self.readouts:
            target = readout.targets[k]
            for template in self.curves_of_zone:
                curve_id = template.id.replace(ZONE_TARGET, target)
                if curve_id in curves:
                    continue
                label = template.label.replace(ZONE_READOUT, readout.label).replace(
                    ZONE_ID, zone
                )
                inherits = template.unit is None and template.conversion is None
                if inherits and readout.conversion is not None and curve_id != target:
                    # the unit of a converted readout is the one of its converted
                    # values, which another selection is not in
                    raise ValueError(
                        f"The curve of a zone '{template.id}' of the map panel "
                        f"'{self.id}' fills in '{curve_id}' of the converted readout "
                        f"'{readout.id}' without a unit of its own; the unit "
                        f"'{readout.unit}' is the one of the converted values of the "
                        f"readout, so a curve of another selection declares its unit."
                    )
                curves[curve_id] = PanelCurve(
                    id=curve_id,
                    label=label,
                    unit=template.unit if template.unit is not None else readout.unit,
                    scale=template.scale,
                    conversion=(
                        readout.conversion
                        if inherits and curve_id == target
                        else template.conversion
                    ),
                )
        return tuple(curves.values())

    def _curves(self) -> list[PanelCurve]:
        """Get every curve of a run of the map: the readouts, then the zones."""
        curves = [
            readout.curve(target)
            for readout in self.readouts
            for target in readout.targets
        ]
        for zone in self.geometry.ids:
            curves.extend(self.zone_curves(zone))
        return curves

    def run_panel(self) -> Panel:
        """Get the panel whose run is the run of the map.

        Its curves are every selection the map reads, the targets of the
        readouts in their order and then the curves of every zone, each once
        (`zone_curves`), its knobs and its simulation are the ones of the map,
        so the service, its cache and the recipe of a bundle run a map as the
        panel it is. It may have more curves than `MAX_CURVES`, which bounds
        the curves a panel draws and not the selections a map reads
        (`MAX_MAP_CURVES`), so it is built from the validated map without the
        validation of a declaration, and it is never written into a model.

        Returns:
            The panel, of the id, the title and the subtitle of the map.
        """
        curves: dict[str, PanelCurve] = {}
        for curve in self._curves():
            curves.setdefault(curve.id, curve)
        return Panel.model_construct(
            id=self.id,
            title=self.title,
            subtitle=self.subtitle,
            knobs=self.knobs,
            curves=tuple(curves.values()),
            simulation=self.simulation,
        )


def map_payload(panel: MapPanel) -> dict[str, Any]:
    """Get the `mappanel/1` payload of a map panel, the shape a renderer sees.

    Args:
        panel: the map panel.

    Returns:
        The payload: its `contract`, the texts and the first time of the
        `map`, its `geometry`, its `readouts`, its knobs as `axes`, its
        `simulation`, its `curves_of_zone` and the `limits` of a request.
        Plain JSON values only, see `map_from_payload`.
    """
    return {
        "contract": MAP_CONTRACT,
        "map": {
            "id": panel.id,
            "title": panel.title,
            "subtitle": panel.subtitle,
            "time": panel.time,
        },
        "geometry": panel.geometry.model_dump(mode="json"),
        "readouts": [readout.model_dump(mode="json") for readout in panel.readouts],
        "axes": [knob.model_dump(mode="json") for knob in panel.knobs],
        "simulation": panel.simulation.model_dump(mode="json"),
        "curves_of_zone": [
            curve.model_dump(mode="json") for curve in panel.curves_of_zone
        ],
        "limits": {
            "end": MAX_END,
            "points": MAX_POINTS,
            "knobs": MAX_KNOBS,
            "polygons": MAX_POLYGONS,
            "readouts": MAX_READOUTS,
            "curves": MAX_MAP_CURVES,
        },
    }


def map_from_payload(payload: Mapping[str, Any]) -> MapPanel:
    """Read the map panel of a `mappanel/1` payload, the inverse of `map_payload`.

    Args:
        payload: the payload.

    Returns:
        The map panel.

    Raises:
        ContractError: for a payload of another contract version.
        pydantic.ValidationError: for a payload which declares no map panel,
            naming the field which is wrong or unknown.
    """
    contract = payload.get("contract")
    if contract != MAP_CONTRACT:
        raise ContractError(
            f"The payload is of the contract {contract!r} and not of {MAP_CONTRACT!r}."
        )
    return MapPanel.model_validate(
        {
            **dict(payload.get("map") or {}),
            "geometry": payload.get("geometry"),
            "readouts": list(payload.get("readouts") or ()),
            "knobs": list(payload.get("axes") or ()),
            "simulation": dict(payload.get("simulation") or {}),
            "curves_of_zone": list(payload.get("curves_of_zone") or ()),
        }
    )


class LiveBinding(BaseModel):
    """An element of a live figure which a simulation draws, see `LiveFigure`.

    Its `x`, `y` and `yerr` are formulas of the math of PEtab over the
    selections of the model in its simulation, evaluated on the result of the
    run, time by time (a binding reads no knob), e.g. `BILE_RATE / M_liver` or `1 - alive`; a
    selection alone is the formula of its values. The values of a formula are
    in the units the model gives its selections, and its result is converted
    into the unit of its axis. The `x` is the time of the simulation, `time`,
    or a formula of no time. The formulas are compiled where a figure is
    served (`sbmlsim.live.binding_formula`): the service evaluates them with
    numpy as `compile_formula` does and a page their tree
    (`sbmlsim.simulator.formula.formula_tree`), the arithmetic to the bit and
    the power and a function of numpy within 4 units in the last place. A
    derived figure has no `yerr`: a page fills the x and the y of an element.

    A binding draws a curve over the rows of one simulation (`simulation`) or
    a curve of one point per simulation (`points`), e.g. the amount excreted
    at the end over the points of a scan of the renal function: the point `k`
    is its `x` and its `y` evaluated on the one row of the simulation
    `points[k]` whose time is `at`, of two rows of that time (a change) the
    last, the state after it, as the reduction `at(x, t)` of an observable
    reads it. The time of a row is the time of the result, with the shift of
    its simulation, in the time unit of the model, so a simulation of a point
    delivers its time in the time unit of the model, and a point whose run
    failed or has no row of that time is `null`. A binding of points has a
    formula as its `x`, never the time, and no error.

    Attributes:
        element: the id of a `curve` element of the spec of the figure.
        simulation: the key of the simulation of the figure which draws a
            curve over its rows; `None` for a binding of `points`.
        points: the keys of the simulations of the figure which draw a curve
            of one point each, in the order of the points, at most
            `MAX_LIVE_SIMULATIONS`; empty for a binding of a `simulation`.
        at: the time every point is read at, in the time unit of the model
            and with the shift of its simulation; with `points` only and
            always.
        x: the formula of its x, `time` (the time of the simulation, delivered
            in its `x_unit`) by default.
        y: the formula of its y, e.g. `"[Cve_hctz]"` or `"1 - alive"`.
        unit: the unit its y is delivered in, the unit of the axis of the
            element in the spec; the unit of its formula in the units of the
            model without.
        yerr: the formula of its error, none without.
        x_unit: the unit of an `x` which is no time, the unit of its formula
            without; the time is delivered in the `x_unit` of its simulation.
        reads: the selections of the model its formulas read, in their order;
            empty for a binding whose formulas are selections alone, which
            read themselves (`selections`).
    """

    model_config = _CONFIG

    element: _Text
    simulation: _Text | None = None
    points: tuple[_Text, ...] = Field(default=(), max_length=MAX_LIVE_SIMULATIONS)
    at: _Number | None = None
    x: _Text = "time"
    y: _Text
    unit: _Text | None = None
    yerr: _Text | None = None
    x_unit: _Text | None = None
    reads: tuple[_Text, ...] = ()

    @model_validator(mode="after")
    def _check_drawn(self) -> Self:
        """Check that the binding draws one simulation or a curve of points.

        Raises:
            ValueError: naming the element, for a binding of neither a
                simulation nor points and for one of both, for `points`
                without `at` and `at` without `points`, and for a binding of
                points whose `x` is the time or which has an error.
        """
        name = f"The element '{self.element}' of a live figure"
        if self.simulation is None and not self.points:
            raise ValueError(
                f"{name} is drawn by neither a simulation nor points; a binding "
                f"names its `simulation` or its `points`."
            )
        if self.simulation is not None and self.points:
            raise ValueError(
                f"{name} is drawn by both the simulation '{self.simulation}' and "
                f"the points {list(self.points)}; a binding names one of them."
            )
        if self.points and self.at is None:
            raise ValueError(
                f"{name} is a curve of points without 'at', the time its points "
                f"are read at."
            )
        if not self.points and self.at is not None:
            raise ValueError(
                f"{name} is read at 'at' = {self.at} without points; a curve "
                f"over the rows of a simulation has no 'at'."
            )
        if self.points and self.x == "time":
            raise ValueError(
                f"{name} is a curve of points over 'time'; every point is read at "
                f"one time, so its x is a formula of the selections."
            )
        if self.points and self.yerr is not None:
            raise ValueError(
                f"{name} is a curve of points with the error '{self.yerr}'; a "
                f"curve of points draws no error."
            )
        return self

    @property
    def simulations(self) -> tuple[str, ...]:
        """The keys of the simulations which draw the binding, in their order.

        The one `simulation`, else the `points`.
        """
        if self.simulation is not None:
            return (self.simulation,)
        return self.points

    @property
    def selections(self) -> tuple[str, ...]:
        """The selections of the model a run of the binding keeps.

        They are its `reads`, and for a binding without them its formulas,
        which are selections alone, but the time.
        """
        if self.reads:
            return self.reads
        return tuple(
            one
            for one in (self.x, self.y, self.yerr)
            if one is not None and one != "time"
        )


class LiveFigure(BaseModel):
    """A figure of an experiment whose curves a renderer simulates: a live figure.

    The figure is the static figure of the experiment, the spec `figure/1` the
    renderer of sbmlsim-core draws (`sbmlsim.plot.resolve.figure_chart`), and
    every curve of it which a simulation draws is bound to that simulation:
    a renderer runs the simulations at the values of the knobs and replaces
    the `x` and the `y` of the bound elements with the curves of the run, and
    the renderer draws the very spec again, so the static figure and its live
    version are one drawing. The study data and every element which is not
    bound are drawn as they are. A live figure is derived from an experiment
    (`sbmlsim.live.live_figures`) and declared in the SBML of a model by
    reference (`ExperimentFigure`).

    A simulation runs as the simulation of a panel: its pre-initialization,
    over which every knob of the figure sets its target, and its changes at
    their times, on the variant it names; its output is `points + 1` times
    from its start to its end, delivered in its `x_unit`.

    Attributes:
        id: the id of the figure, distinct from every panel and map panel of
            its model, the one a page of the app names.
        title: the title of the figure.
        spec: the spec `figure/1` of the figure, as its static version draws
            it.
        bindings: the bound elements, every element at most once and at most
            `MAX_BINDINGS`.
        simulations: the simulations by their key, at most
            `MAX_LIVE_SIMULATIONS`.
        knobs: the knobs of the figure, at most `MAX_KNOBS`; each sets its
            target in every simulation of the figure.
    """

    model_config = _CONFIG

    id: _Text
    title: _Text
    spec: dict[str, Any]
    bindings: tuple[LiveBinding, ...] = Field(max_length=MAX_BINDINGS)
    simulations: Mapping[str, PanelSimulation]
    knobs: tuple[Knob, ...] = Field(default=(), max_length=MAX_KNOBS)

    @property
    def columns(self) -> int:
        """Get the columns of plots the spec lays the figure out in.

        It is `grid.columns` of the spec `figure/1`, 1 for a spec without a
        grid or with a count which is no positive integer, which a shell reads
        in the head of the figure (`sbmlsim.serve.payload.PanelSummary`) to
        size its card before it reads the declaration.
        """
        grid = self.spec.get("grid")
        columns = grid.get("columns") if isinstance(grid, Mapping) else None
        if isinstance(columns, bool) or not isinstance(columns, int):
            return 1
        return max(1, columns)

    @model_validator(mode="after")
    def _check_figure(self) -> Self:
        """Check the bindings against the spec and the simulations.

        Raises:
            ValueError: for more simulations than `MAX_LIVE_SIMULATIONS`;
                naming the ids, for knobs of one id and for an element bound
                twice; naming the element, for an element which is no curve
                of the spec and for a binding of a simulation the figure has
                not, of a simulation or of a point, naming the key, and for a
                curve of points of simulations of different variants; naming
                the knob, for an optional knob (`_check_not_optional`); and the
                errors of the knobs and a simulation a `Panel` of them raises.
        """
        _check_not_optional(f"the live figure '{self.id}'", self.knobs)
        if len(self.simulations) > MAX_LIVE_SIMULATIONS:
            raise ValueError(
                f"The live figure '{self.id}' has {len(self.simulations)} "
                f"simulations, more than {MAX_LIVE_SIMULATIONS}."
            )
        ids = [knob.id for knob in self.knobs]
        twice = sorted({one for one in ids if ids.count(one) > 1})
        if twice:
            raise ValueError(
                f"The knobs of the live figure '{self.id}' declare {twice} twice."
            )
        kinds = {
            str(element.get("id")): element.get("kind")
            for plot in self.spec.get("plots") or ()
            for element in plot.get("elements") or ()
        }
        bound = [binding.element for binding in self.bindings]
        twice = sorted({one for one in bound if bound.count(one) > 1})
        if twice:
            raise ValueError(
                f"The live figure '{self.id}' binds the elements {twice} twice."
            )
        for binding in self.bindings:
            if kinds.get(binding.element) != "curve":
                raise ValueError(
                    f"The element '{binding.element}' of the live figure "
                    f"'{self.id}' is no curve of its spec; a simulation draws a "
                    f"curve."
                )
            for key in binding.simulations:
                if key not in self.simulations:
                    raise ValueError(
                        f"The element '{binding.element}' of the live figure "
                        f"'{self.id}' is drawn by the simulation '{key}', which "
                        f"the figure has not; its simulations are "
                        f"{sorted(self.simulations)}."
                    )
            variants = sorted(
                {str(self.simulations[key].variant) for key in binding.simulations}
            )
            if len(variants) > 1:
                raise ValueError(
                    f"The element '{binding.element}' of the live figure "
                    f"'{self.id}' is drawn by simulations of the variants "
                    f"{variants}; the formulas of a binding read the selections "
                    f"of one model."
                )
        for key in self.simulations:
            # the knobs over a simulation are those of a panel, whose checks
            # of the targets, the derived targets and the dosing apply alike
            self.run_panel(key, validate=True)
        return self

    def run_panel(self, simulation: str, *, validate: bool = False) -> Panel:
        """Get the panel whose run is the run of a simulation of the figure.

        Its curves are the selections the bindings which the simulation draws
        read (`LiveBinding.selections`), a curve over its rows or a point of a
        curve of points, in the units of the model, from which the formulas of
        the bindings are evaluated, its knobs are the knobs of the figure and
        its simulation is the simulation, so the service, its cache and the
        recipe of a bundle run a simulation of a live figure as the panel it
        is. A simulation may draw more curves than `MAX_CURVES`, which bounds
        what a panel draws, so the panel is built without the validation of a
        declaration and never written into a model.

        Args:
            simulation: the key of the simulation.
            validate: whether the panel of the knobs and the simulation without
                curves is validated as a declaration, which the figure does
                when it is created.

        Returns:
            The panel, of the id `<figure id>/<simulation key>`.

        Raises:
            KeyError: for a simulation the figure has not.
        """
        declared = self.simulations[simulation]
        curves: dict[str, PanelCurve] = {}
        for binding in self.bindings:
            if simulation not in binding.simulations:
                continue
            for selection in binding.selections:
                curves.setdefault(selection, PanelCurve(id=selection, label=selection))
        panel_id = f"{self.id}/{simulation}"
        if validate:
            Panel(
                id=panel_id,
                title=self.title,
                knobs=self.knobs,
                curves=(),
                simulation=declared,
            )
        return Panel.model_construct(
            id=panel_id,
            title=self.title,
            knobs=self.knobs,
            curves=tuple(curves.values()),
            simulation=declared,
        )


def live_payload(figure: LiveFigure) -> dict[str, Any]:
    """Get the `livefigure/2` payload of a live figure, the shape a renderer sees.

    Args:
        figure: the live figure.

    Returns:
        The payload: its `contract`, the id and the title of the `figure`, its
        `spec`, its `bindings`, its `simulations` by their key, its knobs as
        `axes` and the `limits` of a request. Plain JSON values only, see
        `live_from_payload`.
    """
    return {
        "contract": LIVE_CONTRACT,
        "figure": {"id": figure.id, "title": figure.title},
        "spec": figure.spec,
        "bindings": [binding.model_dump(mode="json") for binding in figure.bindings],
        "simulations": {
            key: simulation.model_dump(mode="json")
            for key, simulation in figure.simulations.items()
        },
        "axes": [knob.model_dump(mode="json") for knob in figure.knobs],
        "limits": {
            "end": MAX_END,
            "points": MAX_POINTS,
            "knobs": MAX_KNOBS,
            "simulations": MAX_LIVE_SIMULATIONS,
            "bindings": MAX_BINDINGS,
        },
    }


def live_from_payload(payload: Mapping[str, Any]) -> LiveFigure:
    """Read the live figure of a `livefigure/2` payload, the inverse of `live_payload`.

    Args:
        payload: the payload.

    Returns:
        The live figure.

    Raises:
        ContractError: for a payload of another contract version.
        pydantic.ValidationError: for a payload which declares no live figure,
            naming the field which is wrong or unknown.
    """
    contract = payload.get("contract")
    if contract != LIVE_CONTRACT:
        raise ContractError(
            f"The payload is of the contract {contract!r} and not of {LIVE_CONTRACT!r}."
        )
    return LiveFigure.model_validate(
        {
            **dict(payload.get("figure") or {}),
            "spec": dict(payload.get("spec") or {}),
            "bindings": list(payload.get("bindings") or ()),
            "simulations": dict(payload.get("simulations") or {}),
            "knobs": list(payload.get("axes") or ()),
        }
    )


class ExperimentFigure(BaseModel):
    """The declaration of a live figure in a model: a figure of an experiment.

    A live figure carries the spec of its static figure, which is drawn from
    the results of a run of its experiment, so the model declares it by
    reference: the experiment of the project of the model and the key of its
    figure, with the knobs of the live figure, and the live figure is derived
    where it is served, from a run of that experiment
    (`sbmlsim.live.live_figure_of`), as the study data of a panel is read from
    the data of the project where it is served.

    Attributes:
        id: the id of the live figure, distinct from every panel and map panel
            of its model, the one a page of the app names.
        title: the title of the live figure, which a page shows before the
            figure is derived.
        subtitle: the question the figure answers, shown below the title.
        experiment: the name of the class of the experiment among the
            experiments of the project, see
            `sbmlsim.project.Project.experiment_classes`.
        figure: the key of the figure among the figures of the experiment.
        knobs: the knobs of the live figure, at most `MAX_KNOBS`, see
            `LiveFigure`.
        points: the intervals of a grid of output times of every simulation
            of the live figure, at most `MAX_POINTS`, an opt-in; `None` runs
            the output of the experiment, the steps of the integrator or its
            times, so the live figure at the defaults of its knobs draws the
            curves of the static figure.
    """

    model_config = _CONFIG

    id: _Text
    title: _Text
    subtitle: str = ""
    experiment: _Text
    figure: _Text
    knobs: tuple[Knob, ...] = Field(default=(), max_length=MAX_KNOBS)
    points: int | None = Field(default=None, ge=2, le=MAX_POINTS)

    @model_validator(mode="after")
    def _check_knobs(self) -> Self:
        """Check that the knobs have distinct ids and are not optional.

        Raises:
            ValueError: naming the ids which are declared twice, and naming the
                knob, for an optional knob (`_check_not_optional`).
        """
        _check_not_optional(f"the live figure '{self.id}'", self.knobs)
        ids = [knob.id for knob in self.knobs]
        twice = sorted({one for one in ids if ids.count(one) > 1})
        if twice:
            raise ValueError(
                f"The knobs of the live figure '{self.id}' declare {twice} twice."
            )
        return self


class PanelPopulation(BaseModel):
    """The virtual patients of a population panel: their number and their draws.

    Every patient is drawn from the distributions of `draws`, whose
    parameters may read the knobs of the panel, a measured quantity around
    its known value when its optional knob is known (`measured`), and sets
    the targets of the model by the formulas of `targets`; the compilation to
    formulas of the knobs and seeded standard normal scores is
    `sbmlsim.population.compiler.compile_population`, see
    `PopulationPanel.compiled`.

    Attributes:
        n: the patients, at most `MAX_DRAWS`.
        seed: the seed of the scores of the patients, so every reader draws
            the same patients, at most `MAX_SEED`.
        draws: the distributions the patients are drawn from, at least one;
            the names of their quantities are distinct.
        measured: the quantities which are known with an error when the
            optional knob their value reads is known, each of a drawn
            quantity and at most once.
        targets: the formulas of the targets of the model, by the target (an
            SBML `SId`), over the knobs, the flags `known_<id>` of the
            optional knobs, the draws, numbers and constant parameters of the
            model; a formula may read any knob of the panel.
    """

    model_config = _CONFIG

    n: int = Field(ge=1, le=MAX_DRAWS)
    seed: int = Field(ge=0, le=MAX_SEED)
    draws: tuple[Draw, ...] = Field(min_length=1)
    measured: tuple[Measured, ...] = ()
    targets: Mapping[str, str] = {}

    @property
    def names(self) -> tuple[str, ...]:
        """Get the names of the drawn quantities, in the order of the draws.

        A multivariate normal gives the names of its coordinates in their
        order.
        """
        return tuple(
            name
            for draw in self.draws
            for name in (
                draw.names if isinstance(draw, MultivariateNormal) else (draw.name,)
            )
        )

    @model_validator(mode="after")
    def _check_population(self) -> Self:
        """Check the names of the draws, the measured quantities and the targets.

        Raises:
            ValueError: naming them, for names of draws which are declared
                twice or take the prefix `DRAW_PREFIX`, for a measured quantity
                which is no draw or is measured twice, and naming the target,
                for a target which is no `SId` or takes the prefix
                `DRAW_PREFIX` and for a formula which is empty.
        """
        names = self.names
        twice = sorted({name for name in names if names.count(name) > 1})
        if twice:
            raise ValueError(f"The draws {twice} of a population are declared twice.")
        for name in names:
            if name.startswith(DRAW_PREFIX):
                raise ValueError(
                    f"The draw '{name}' takes the prefix '{DRAW_PREFIX}' of the "
                    f"curve of a draw in the run of a population."
                )
        measured: list[str] = []
        for one in self.measured:
            if one.name not in names:
                raise ValueError(
                    f"The measured '{one.name}' is no draw of the population; its "
                    f"draws are {list(names)}."
                )
            if one.name in measured:
                raise ValueError(f"The draw '{one.name}' is measured twice.")
            measured.append(one.name)
        for target, formula in self.targets.items():
            if _SID.fullmatch(target) is None:
                raise ValueError(
                    f"The target '{target}' of a population is no SId: a target is "
                    f"an entity of the model."
                )
            if target.startswith(DRAW_PREFIX):
                raise ValueError(
                    f"The target '{target}' of a population takes the prefix "
                    f"'{DRAW_PREFIX}' of the curve of a draw."
                )
            if not formula.strip():
                raise ValueError(
                    f"The target '{target}' of a population needs its formula."
                )
        return self

    def formulas(self) -> list[str]:
        """Get every formula of the population which may read a knob.

        Returns:
            The parameters of the draws which are formulas, the known values of
            the measured quantities and the formulas of the targets.
        """
        formulas: list[str] = []
        for draw in self.draws:
            parameters: tuple[float | str, ...]
            match draw:
                case Normal():
                    parameters = (draw.mean, draw.sd)
                case LogNormal():
                    parameters = (draw.s, draw.scale)
                case MultivariateNormal():
                    # its tables are numbers, its lookup a knob (`lookups`)
                    parameters = ()
                case _:
                    assert_never(draw)
            formulas.extend(p for p in parameters if isinstance(p, str))
        formulas.extend(one.value for one in self.measured)
        formulas.extend(self.targets.values())
        return formulas


class PanelScanAxis(BaseModel):
    """The scan of a population panel: the values of one of its range knobs.

    Every patient is simulated at every value, so a population panel answers
    how its patients change along the knob, e.g. the resected fraction of a
    liver; its other knobs take one value each.

    Attributes:
        knob: the id of the knob, a range knob of the panel which is not
            optional, with or without a target; a knob without one enters the
            simulation through the formulas which read it.
        values: the values of the scan, at least one and at most
            `MAX_SCAN_VALUES`, distinct and inside the bounds of the knob, in
            the unit of the knob.
    """

    model_config = _CONFIG

    knob: _Text
    values: tuple[_Number, ...] = Field(min_length=1, max_length=MAX_SCAN_VALUES)

    @model_validator(mode="after")
    def _check_values(self) -> Self:
        """Check that the values of the scan are distinct.

        Raises:
            ValueError: naming the values, for a value given twice.
        """
        twice = sorted({v for v in self.values if self.values.count(v) > 1})
        if twice:
            raise ValueError(
                f"The scan of the knob '{self.knob}' gives the values {twice} twice."
            )
        return self


class PanelScalar(BaseModel):
    """A scalar of a population panel: one value per patient of its run.

    Attributes:
        id: the id of the scalar, an SBML `SId`, distinct from the knobs, the
            draws and the other scalars of its panel; a later scalar reads it
            by this id.
        formula: the formula of the scalar, see
            `sbmlsim.simulator.formula.scalar_tree`: the math of PEtab over
            the knobs, the flags of the optional knobs, the draws, the earlier
            scalars and the reductions of the curves of the run (`at`, `max`,
            `min`, `loglinear_intercept`, `loglinear_slope`), parsed where the
            panel is compiled and not where it is declared.
        unit: the unit the scalar is delivered in, its derived unit without.
        label: the scalar as it is shown, its id without.
    """

    model_config = _CONFIG

    id: _Text
    formula: _Text
    unit: _Text | None = None
    label: _Text | None = None

    @field_validator("id")
    @classmethod
    def _check_id(cls, value: str) -> str:
        """Check that the id is an `SId`.

        Raises:
            ValueError: naming the id, for an id which is no `SId`.
        """
        if _SID.fullmatch(value) is None:
            raise ValueError(
                f"The id '{value}' of a scalar is no SId: a later scalar reads it "
                f"by its id, a letter or '_' and then letters, digits and '_'."
            )
        return value


class ScalarBoxPlot(BaseModel):
    """The box plot of a scalar of a population panel, one box per value of its scan.

    The box is the one of `sbmlsim.sensitivity.plots.box_stats`: the median,
    the quartiles, the whiskers at 1.5 times the interquartile range and the
    outliers beyond them.

    Attributes:
        kind: the discriminator, `box`.
        scalar: the id of the scalar, a scalar of the panel.
        y_label: the label of the value axis, the label of the scalar without.
        y_min: the lower limit of the value axis, `None` fits the axis.
        y_max: the upper limit of the value axis, `None` fits the axis.
    """

    model_config = _CONFIG

    kind: Literal["box"] = "box"
    scalar: _Text
    y_label: str = ""
    y_min: float | None = Field(default=None, allow_inf_nan=False)
    y_max: float | None = Field(default=None, allow_inf_nan=False)

    @model_validator(mode="after")
    def _check_limits(self) -> Self:
        """Check that the limits of the value axis are an interval.

        Raises:
            ValueError: naming both, for a `y_min` which is not below `y_max`.
        """
        if (
            self.y_min is not None
            and self.y_max is not None
            and self.y_min >= self.y_max
        ):
            raise ValueError(
                f"The box plot of '{self.scalar}' needs y_min < y_max, not "
                f"y_min={self.y_min} and y_max={self.y_max}."
            )
        return self


class DrawHistogram(BaseModel):
    """The histogram of a drawn quantity of the patients of a population panel.

    The bins are of equal width over the range of the drawn values.

    Attributes:
        kind: the discriminator, `histogram`.
        draw: the name of the drawn quantity, a draw of the population.
        bins: the bins, `DEFAULT_BINS` by default and at most `MAX_BINS`.
        x_label: the label of the axis of the values, the name of the draw
            without.
    """

    model_config = _CONFIG

    kind: Literal["histogram"] = "histogram"
    draw: _Text
    bins: int = Field(default=DEFAULT_BINS, ge=1, le=MAX_BINS)
    x_label: str = ""


#: a plot of a population panel: the box plot of a scalar or the histogram of
#: a draw
type PopulationPlot = Annotated[
    ScalarBoxPlot | DrawHistogram, Field(discriminator="kind")
]


class _Compiled:
    """The compiled population and the selections of a population panel, kept.

    A cache, which is no part of the value of the panel: two panels are equal
    whatever they compiled, and a pickle and a copy carry an empty cache. A
    value is kept with the fields of the panel it was computed from and is
    read only for those very objects, so a copy of the panel which shares the
    cache (`model_copy`, which copies the private attributes as they are)
    computes its own; a lock makes the read, the computation and the write of
    a value one step, so a panel and such a copy computing on two threads
    each get the value of their own fields, and a value is computed once.
    """

    __slots__ = ("_entries", "_lock")

    def __init__(self) -> None:
        """Create an empty cache."""
        self._lock = threading.Lock()
        self._entries: dict[str, tuple[tuple[object, ...], Any]] = {}

    def get[T](
        self, name: str, inputs: tuple[object, ...], compute: Callable[[], T]
    ) -> T:
        """Get a value of the cache, computed for the fields it reads.

        Args:
            name: the name of the value.
            inputs: the fields of the panel the value is computed from,
                compared by their identity.
            compute: the computation of the value from these fields.

        Returns:
            The value kept for these very fields, else the value `compute`
            gives, which is kept with them.

        Raises:
            Exception: whatever `compute` raises, which keeps nothing.
        """
        with self._lock:
            entry = self._entries.get(name)
            if entry is not None and all(
                a is b for a, b in zip(entry[0], inputs, strict=True)
            ):
                return entry[1]
            value = compute()
            self._entries[name] = (inputs, value)
            return value

    @override
    def __eq__(self, other: object) -> bool:
        """Every cache equals every other one."""
        return isinstance(other, _Compiled)

    __hash__ = None

    @override
    def __reduce__(self) -> tuple[type[_Compiled], tuple[()]]:
        """Pickle an empty cache: a compiled population holds read-only views."""
        return (_Compiled, ())

    def __copy__(self) -> _Compiled:
        """Copy the cache as an empty one."""
        return _Compiled()

    def __deepcopy__(self, memo: dict[int, Any]) -> _Compiled:
        """Copy the cache as an empty one."""
        return _Compiled()


class PopulationPanel(BaseModel):
    """A population panel of a model: virtual patients over the scan of a knob.

    The panel draws `population.n` virtual patients (`PanelPopulation`),
    whose distributions may read the knobs, simulates every patient at every
    value of its scan (`scan`) with the explicit output times of its
    simulation, and summarizes every run by its scalars (`scalars`), which
    its plots show as boxes per value of the scan, besides the histograms of
    the draws (`plots`). A reader sets the knobs and leaves an optional knob
    unknown or gives its value. The run of the patients is the run of the
    panel of its selections and draws (`run_panel`).

    The declaration reads its formulas with the parser of the formulas of
    sbmlsim, imported where they are read, to know the knobs they read
    (`_check_knobs`), so a formula of the population or a scalar which is no
    math is refused where the panel is declared; the population is compiled
    where it is used (`compiled`), which the service does when it starts.

    Attributes:
        id: the id of the panel, distinct from every panel, map panel and
            live figure of its model, the one a page of the app names.
        title: the title of the panel.
        subtitle: the question the panel answers, shown below the title.
        knobs: the knobs of the panel, at most `MAX_KNOBS`, of ids distinct
            from the draws and the scalars; a knob without a target, an
            optional knob among them, is read by a formula of the population
            or of a scalar, or by the lookup of a multivariate normal.
        simulation: the simulation of every patient, of the output `times`
            and without a dosing protocol, an uncertainty and a steady state.
        population: the virtual patients, see `PanelPopulation`.
        scan: the scan of a range knob of the panel, see `PanelScanAxis`;
            the patients times the values of the scan are at most
            `MAX_DRAWS` times `MAX_SCAN_VALUES` simulations.
        scalars: the scalars of every patient, at least one and at most
            `MAX_SCALARS`, in their order, each of which may read the ones
            before it.
        plots: the plots of the panel, at least one, each of a scalar or a
            draw of the panel.
    """

    model_config = _CONFIG

    id: _Text
    title: _Text
    subtitle: str = ""
    knobs: tuple[Knob, ...] = Field(max_length=MAX_KNOBS)
    simulation: PanelSimulation
    population: PanelPopulation
    scan: PanelScanAxis
    scalars: tuple[PanelScalar, ...] = Field(min_length=1, max_length=MAX_SCALARS)
    plots: tuple[PopulationPlot, ...] = Field(min_length=1)

    _cache: _Compiled = PrivateAttr(default_factory=_Compiled)

    @model_validator(mode="after")
    def _check_simulation(self) -> Self:
        """Check that every patient simulates the explicit output times.

        The scalars reduce the curves of a run at times of its output, which
        every patient shares, and a population is its own uncertainty.

        Raises:
            ValueError: naming the panel, for a simulation of another output
                than `times`, for one of a dosing protocol, of an uncertainty
                or of a steady state.
        """
        simulation = self.simulation
        if simulation.output != "times":
            raise ValueError(
                f"The population panel '{self.id}' simulates the output "
                f"'{simulation.output}'; a population simulates its explicit output "
                f"'times', which every patient shares."
            )
        refused = {
            "a dosing protocol": bool(simulation.dosing),
            "an uncertainty": simulation.uncertainty is not None,
            "a steady state": simulation.steady_state is not None,
        }
        for what, declared in refused.items():
            if declared:
                raise ValueError(
                    f"The simulation of the population panel '{self.id}' has "
                    f"{what}, which a population does not simulate."
                )
        return self

    @model_validator(mode="after")
    def _check_ids(self) -> Self:
        """Check that the knobs, the scalars and the draws have distinct ids.

        They are one namespace: a scalar reads every one of them by its id.

        Raises:
            ValueError: naming the panel and the ids, for an id which is
                declared twice, and for an id of a knob or a scalar which
                takes a reserved prefix (`known_`, `score_` or
                `DRAW_PREFIX`).
        """
        ids = [
            *(knob.id for knob in self.knobs),
            *(scalar.id for scalar in self.scalars),
            *self.population.names,
        ]
        twice = sorted({one for one in ids if ids.count(one) > 1})
        if twice:
            raise ValueError(
                f"The population panel '{self.id}' declares {twice} twice among its "
                f"knobs, scalars and draws; a scalar reads each of them by its id."
            )
        reserved = (*RESERVED_PREFIXES, DRAW_PREFIX)
        for one in ids[: len(self.knobs) + len(self.scalars)]:
            if one.startswith(reserved):
                raise ValueError(
                    f"The id '{one}' of the population panel '{self.id}' takes a "
                    f"reserved prefix of {list(reserved)}."
                )
        return self

    @model_validator(mode="after")
    def _check_draws(self) -> Self:
        """Check that the lookups of the draws read knobs of the panel.

        Raises:
            ValueError: naming the panel and the knob, for a lookup of a knob
                which the panel does not declare.
        """
        knobs = sorted(knob.id for knob in self.knobs)
        for draw in self.population.draws:
            if (
                isinstance(draw, MultivariateNormal)
                and draw.by is not None
                and draw.by.knob not in knobs
            ):
                raise ValueError(
                    f"The multivariate normal of {list(draw.names)} of the "
                    f"population panel '{self.id}' looks up the knob "
                    f"'{draw.by.knob}', which is none of its knobs {knobs}."
                )
        return self

    @model_validator(mode="after")
    def _check_knobs(self) -> Self:
        """Check the knobs as the knobs of a panel and that every one is used.

        Raises:
            ValueError: the errors of the knobs which are not optional and the
                simulation a `Panel` of them raises; naming the knob, for a
                knob without a target which no formula of the population, no
                lookup and no scalar reads, an optional knob among them; the
                errors of `_read_knobs`.
        """
        Panel(
            id=self.id,
            title=self.title,
            knobs=tuple(knob for knob in self.knobs if not knob.optional),
            curves=(),
            simulation=self.simulation,
        )
        read = self._read_knobs()
        for knob in self.knobs:
            if knob.target is None and knob.id not in read:
                raise ValueError(
                    f"The knob '{knob.id}' of the population panel '{self.id}' sets "
                    f"no target and nothing reads it; a knob without a target is "
                    f"read by a formula of the population or of a scalar, or by a "
                    f"lookup."
                )
        return self

    @model_validator(mode="after")
    def _check_scan(self) -> Self:
        """Check that the scan is of a range knob of the panel, inside its bounds.

        Raises:
            ValueError: naming the knob, for a knob which the panel does not
                declare, which is no range knob or which is optional, and for
                a value outside its bounds.
        """
        knobs = {knob.id: knob for knob in self.knobs}
        knob = knobs.get(self.scan.knob)
        if knob is None:
            raise ValueError(
                f"The population panel '{self.id}' scans the knob "
                f"'{self.scan.knob}', which is none of its knobs {sorted(knobs)}."
            )
        if knob.kind != "range":
            raise ValueError(
                f"The population panel '{self.id}' scans the knob '{knob.id}' of "
                f"the kind '{knob.kind}'; a scan is of a range knob."
            )
        if knob.optional:
            raise ValueError(
                f"The population panel '{self.id}' scans the knob '{knob.id}', "
                f"which is optional; a scanned knob has a value at every point."
            )
        low, high = knob.min, knob.max
        assert low is not None and high is not None  # a range knob has its bounds
        outside = [v for v in self.scan.values if not low <= v <= high]
        if outside:
            raise ValueError(
                f"The values {outside} of the scan of the knob '{knob.id}' of the "
                f"population panel '{self.id}' are outside its bounds "
                f"[{low}, {high}]."
            )
        return self

    @model_validator(mode="after")
    def _check_scan_draws(self) -> Self:
        """Check that no draw reads the knob of the scan.

        The patients are the same at every value of the scan, which the boxes
        of a scalar compare and the histogram of a draw shows once, so a draw
        does not depend on the value of the scan: neither a parameter of its
        distribution, nor the lookup of a multivariate normal, nor the known
        value of a measured quantity reads the knob of the scan. A target of
        the population may read it.

        Raises:
            ValueError: naming the panel, the draw and the knob, for a draw
                which reads the knob of the scan.
        """
        from sbmlsim.simulator.formula import compile_formula

        knob = self.scan.knob

        def reads(formula: float | str) -> bool:
            """Check whether a parameter of a draw reads the knob of the scan."""
            if not isinstance(formula, str):
                return False
            symbols = compile_formula(formula).symbols
            return knob in symbols or f"{KNOWN_PREFIX}{knob}" in symbols

        read: list[tuple[str, str]] = []
        for draw in self.population.draws:
            match draw:
                case Normal():
                    if reads(draw.mean) or reads(draw.sd):
                        read.append((draw.name, "a parameter of its distribution"))
                case LogNormal():
                    if reads(draw.s) or reads(draw.scale):
                        read.append((draw.name, "a parameter of its distribution"))
                case MultivariateNormal():
                    if draw.by is not None and draw.by.knob == knob:
                        read.extend((name, "its lookup") for name in draw.names)
                case _:
                    assert_never(draw)
        read.extend(
            (one.name, "its measured value")
            for one in self.population.measured
            if reads(one.value)
        )
        if read:
            name, what = read[0]
            raise ValueError(
                f"The draw '{name}' of the population panel '{self.id}' reads the "
                f"knob '{knob}' of its scan by {what}; the patients are the same "
                f"at every value of the scan, so no draw reads its knob."
            )
        return self

    @model_validator(mode="after")
    def _check_plots(self) -> Self:
        """Check that a box plot names a scalar and a histogram a draw.

        Raises:
            ValueError: naming the panel and the name, for a box plot of no
                scalar and for a histogram of no draw of the panel.
        """
        scalars = [scalar.id for scalar in self.scalars]
        draws = list(self.population.names)
        for plot in self.plots:
            if isinstance(plot, ScalarBoxPlot) and plot.scalar not in scalars:
                raise ValueError(
                    f"A box plot of the population panel '{self.id}' shows "
                    f"'{plot.scalar}', which is none of its scalars {scalars}."
                )
            if isinstance(plot, DrawHistogram) and plot.draw not in draws:
                raise ValueError(
                    f"A histogram of the population panel '{self.id}' shows "
                    f"'{plot.draw}', which is none of its draws {draws}."
                )
        return self

    @model_validator(mode="after")
    def _check_targets(self) -> Self:
        """Check that the population sets its targets alone.

        Raises:
            ValueError: naming the panel and the target, for a target of the
                population which a knob, the pre-initialization or a derived
                target of the simulation sets as well.
        """
        knobs = {knob.target: knob.id for knob in self.knobs if knob.target}
        for target in self.population.targets:
            if target in knobs:
                raise ValueError(
                    f"The target '{target}' of the population panel '{self.id}' is "
                    f"set by its knob '{knobs[target]}' as well; a target of the "
                    f"population is set by its formula alone."
                )
            if target in self.simulation.preinit:
                raise ValueError(
                    f"The target '{target}' of the population panel '{self.id}' is "
                    f"set by the preinit of its simulation as well; a target of "
                    f"the population is set by its formula alone."
                )
            if target in self.simulation.derived:
                raise ValueError(
                    f"The target '{target}' of the population panel '{self.id}' is "
                    f"a derived target of its simulation as well; a target of the "
                    f"population is set by its formula alone."
                )
        return self

    def _read_knobs(self) -> set[str]:
        """Get the knobs the formulas, the lookups and the scalars of the panel read.

        The formulas of the population and the derived targets are read with
        `sbmlsim.simulator.formula.compile_formula` and the scalars with
        `scalar_tree` (`_scalar_trees`), both imported here, so this module
        loads no parser where it is imported; the flag `known_<id>` of a knob
        reads the knob.

        Returns:
            The identifiers read, among them the ids of the knobs which are read.

        Raises:
            ValueError: naming the formula, for a formula of the population or
                of a derived target which is no math, and the errors of
                `_scalar_trees`.
        """
        from sbmlsim.simulator.formula import compile_formula

        read: set[str] = set()
        for formula in (*self.population.formulas(), *self.simulation.derived.values()):
            try:
                read.update(compile_formula(formula).symbols)
            except ValueError as err:
                raise ValueError(
                    f"The formula '{formula}' of the population panel '{self.id}' "
                    f"is no math: {err}"
                ) from err
        for _, tree in self._scalar_trees():
            stack: list[Any] = [tree]
            while stack:
                node = stack.pop()
                if not isinstance(node, list):
                    continue
                if node[0] in ("knob", "known"):
                    read.add(node[1])
                else:
                    stack.extend(node[1:])
        read |= {
            draw.by.knob
            for draw in self.population.draws
            if isinstance(draw, MultivariateNormal) and draw.by is not None
        }
        read |= {
            one.removeprefix(KNOWN_PREFIX)
            for one in read
            if one.startswith(KNOWN_PREFIX)
        }
        return read

    def scalar_trees(self) -> tuple[tuple[PanelScalar, Any], ...]:
        """Get the tree of every scalar of the panel, in their order, kept.

        They are read once (`_scalar_trees`) and kept on the panel, so a run
        of the service evaluates them without parsing their formulas.

        Returns:
            Every scalar with its tree, see
            `sbmlsim.simulator.formula.scalar_tree`.

        Raises:
            ValueError: the errors of `_scalar_trees`.
        """
        return self._cache.get(
            "trees", self._inputs(), lambda: tuple(self._scalar_trees())
        )

    def _scalar_trees(self) -> list[tuple[PanelScalar, Any]]:
        """Get the tree of every scalar of the panel, in their order.

        Returns:
            Every scalar with its tree, see
            `sbmlsim.simulator.formula.scalar_tree`, which is imported here.

        Raises:
            ValueError: naming the scalar, the errors of `scalar_tree`, e.g. a
                formula which is no math or reads what a scalar cannot read.
        """
        from sbmlsim.simulator.formula import scalar_tree

        knobs = [knob.id for knob in self.knobs]
        optional = [knob.id for knob in self.knobs if knob.optional]
        trees: list[tuple[PanelScalar, Any]] = []
        for scalar in self.scalars:
            try:
                tree = scalar_tree(
                    scalar.formula,
                    knobs=knobs,
                    optional=optional,
                    draws=self.population.names,
                    scalars=[one.id for one, _ in trees],
                    times=self.simulation.times,
                )
            except ValueError as err:
                raise ValueError(
                    f"The scalar '{scalar.id}' of the population panel '{self.id}' "
                    f"is not read: {err}"
                ) from err
            trees.append((scalar, tree))
        return trees

    def _inputs(self) -> tuple[object, ...]:
        """Get the fields the compilation and the selections are computed from."""
        return (self.knobs, self.population, self.scalars, self.simulation)

    def compiled(self) -> CompiledPopulation:
        """Get the population compiled to formulas of knobs, flags and scores.

        It is compiled once and kept on the panel, see
        `sbmlsim.population.compiler.compile_population`, which is imported
        here, so this module loads no numpy and no parser where it is
        imported.

        Returns:
            The compiled population.

        Raises:
            ValueError: the errors of `compile_population`, e.g. a formula
                which is no math.
        """
        from sbmlsim.population.compiler import compile_population

        population = self.population
        return self._cache.get(
            "compiled",
            self._inputs(),
            lambda: compile_population(
                self.knobs, population.draws, population.measured, population.targets
            ),
        )

    def selections(self) -> tuple[str, ...]:
        """Get the selections of the model the scalars of the panel read.

        They are the selections inside the reductions of the scalars, read
        from their trees (`_scalar_trees`), once, and kept on the panel.

        Returns:
            The selections, in the order of the scalars, sorted within a
            scalar, each once.

        Raises:
            ValueError: the errors of `_scalar_trees`, and naming the
                selection, for one which takes the prefix `DRAW_PREFIX`.
        """
        return self._cache.get("selections", self._inputs(), self._selections)

    def _selections(self) -> tuple[str, ...]:
        """Compute the selections of the scalars, see `selections`."""
        from sbmlsim.simulator.formula import tree_selections

        found: dict[str, None] = {}
        for scalar, tree in self._scalar_trees():
            for selection in sorted(tree_selections(tree)):
                if selection.startswith(DRAW_PREFIX):
                    raise ValueError(
                        f"The scalar '{scalar.id}' of the population panel "
                        f"'{self.id}' reads '{selection}', which takes the "
                        f"prefix '{DRAW_PREFIX}' of the curve of a draw; a "
                        f"scalar reads a draw by its name."
                    )
                found.setdefault(selection)
        return tuple(found)

    def run_panel(self) -> Panel:
        """Get the panel whose run is the run of the patients.

        Its curves are the selections the scalars read (`selections`) and then
        the drawn value of every patient, `DRAW_PREFIX` and the name of every
        draw, all in the units of the model, its knobs and its simulation are
        the ones of the population, so the service and the recipe of a bundle
        run the patients as the panel it is. It is built from the validated
        population without the validation of a declaration, as
        `MapPanel.run_panel`, since a population panel has optional knobs, and
        it is never written into a model.

        Returns:
            The panel, of the id, the title and the subtitle of the population.

        Raises:
            ValueError: the errors of `selections`.
        """
        curves = [
            *(
                PanelCurve(id=selection, label=selection)
                for selection in self.selections()
            ),
            *(
                PanelCurve(id=f"{DRAW_PREFIX}{name}", label=name)
                for name in self.population.names
            ),
        ]
        return Panel.model_construct(
            id=self.id,
            title=self.title,
            subtitle=self.subtitle,
            knobs=self.knobs,
            curves=tuple(curves),
            simulation=self.simulation,
        )


def population_payload(panel: PopulationPanel) -> dict[str, Any]:
    """Get the `populationpanel/1` payload of a population panel, as a renderer sees it.

    Args:
        panel: the population panel.

    Returns:
        The payload: its `contract`, the texts of the `panel`, its knobs as
        `axes`, its `simulation`, its `population`, its `scan`, its
        `scalars`, its `plots` and the `limits` of a population. Plain JSON
        values only, see `population_from_payload`.
    """
    return {
        "contract": POPULATION_CONTRACT,
        "panel": {"id": panel.id, "title": panel.title, "subtitle": panel.subtitle},
        "axes": [knob.model_dump(mode="json") for knob in panel.knobs],
        "simulation": panel.simulation.model_dump(mode="json"),
        "population": panel.population.model_dump(mode="json"),
        "scan": panel.scan.model_dump(mode="json"),
        "scalars": [scalar.model_dump(mode="json") for scalar in panel.scalars],
        "plots": [plot.model_dump(mode="json") for plot in panel.plots],
        "limits": {
            "draws": MAX_DRAWS,
            "scalars": MAX_SCALARS,
            "scan_values": MAX_SCAN_VALUES,
            "coordinates": MAX_POPULATION_COORDINATES,
            "bins": MAX_BINS,
            "knobs": MAX_KNOBS,
        },
    }


def population_from_payload(payload: Mapping[str, Any]) -> PopulationPanel:
    """Read the population panel of a `populationpanel/1` payload.

    It is the inverse of `population_payload`; the `limits` of a payload are
    the ones of the package which wrote it and are not read back.

    Args:
        payload: the payload.

    Returns:
        The population panel.

    Raises:
        ContractError: for a payload of another contract version.
        pydantic.ValidationError: for a payload which declares no population
            panel, naming the field which is wrong or unknown.
    """
    contract = payload.get("contract")
    if contract != POPULATION_CONTRACT:
        raise ContractError(
            f"The payload is of the contract {contract!r} and not of "
            f"{POPULATION_CONTRACT!r}."
        )
    return PopulationPanel.model_validate(
        {
            **dict(payload.get("panel") or {}),
            "knobs": list(payload.get("axes") or ()),
            "simulation": dict(payload.get("simulation") or {}),
            "population": dict(payload.get("population") or {}),
            "scan": dict(payload.get("scan") or {}),
            "scalars": list(payload.get("scalars") or ()),
            "plots": list(payload.get("plots") or ()),
        }
    )


#: what a page of an app may name: a panel, a map panel, a live figure or a
#: population panel of the model, by its id, which they share
type PagePart = Panel | MapPanel | ExperimentFigure | PopulationPanel


class Scenario(BaseModel):
    """A named state of the knobs of a page of an app, e.g. an example patient.

    A reader who picks a scenario sets every knob it names to its value at
    once, e.g. the creatinine clearance and the dose of a patient of a
    severe renal impairment; a knob it does not name keeps the value it has.
    The knobs a scenario names are knobs some panel of its page declares, and
    each value is a value of that knob in every panel which declares it,
    which is checked where the models of a service are registered
    (`sbmlsim.serve.runner.ModelRegistry.of`) and not here, since the panels
    are read from the SBML of the model.

    Attributes:
        id: the id of the scenario, an SBML `SId` (`_SID`), distinct within
            its page.
        label: the scenario as it is shown, e.g. `"severe impairment, 12.5
            mg"`; it is not empty.
        values: the value of every knob the scenario sets, by the id of the
            knob, in the unit of the knob; at least one.
    """

    model_config = _CONFIG

    id: str
    label: str
    values: Mapping[str, Annotated[float, Field(allow_inf_nan=False)]]

    @model_validator(mode="after")
    def _check_scenario(self) -> Self:
        """Check the id, the label and the values of the scenario.

        Raises:
            ValueError: naming the id, for an id which is no `SId`, for an
                empty label and for a scenario which sets no knob.
        """
        if _SID.fullmatch(self.id) is None:
            raise ValueError(
                f"The id '{self.id}' of a scenario of an app is no SId: the id of a "
                f"scenario is a letter or '_' and then letters, digits and '_', "
                f"e.g. 'healthy'."
            )
        if not self.label.strip():
            raise ValueError(f"The scenario '{self.id}' of an app needs its label.")
        if not self.values:
            raise ValueError(
                f"The scenario '{self.id}' of an app sets no knob; a scenario is "
                f"the values of the knobs it sets."
            )
        return self


class AppFigure(BaseModel):
    """The figure of the model an app shows, which a reader clicks to pick panels.

    Attributes:
        svg: the drawing as inline svg text, not blank, at most `MAX_FIGURE_BYTES`
            bytes in UTF-8; its `data-k` attributes name the parts a reader clicks,
            and its `data-bind` attributes bind elements to the knobs of the
            pages which show it, which the drawing follows, see
            `sbmlsim.panel_drawing`.
            It is trusted markup from the model package which assembles the
            app, the origin of the panels and the model itself, and not user
            input, so it is inserted as it is and not sanitized.
        title: the figure as it is shown; it is not empty.
        credit: the source of the drawing, shown below it; free text, none
            without.
        panels: the panel ids a click selects, by the key path of the part,
            the `data-k` attributes from the outside in joined by `/`, e.g.
            `li` or `li/sub:gli`. Which panels exist is checked by `App`.
        knobs: the knob ids a click opens, by the key path of the part (its
            region), e.g. the flow of a pump of a drawing of a perfusion
            circuit: a region of a drawing which is a control panel. A key
            path of a drawing which the renderer of sbmlsim-core drew names
            the id of an element (`data-element`) where a part has no
            `data-k`. A knob of a region is a knob of every page which shows
            the figure, which the shell of the page owns, see
            `App.check_figure_knobs`.
        values: the knob id whose value is printed beside a region, by its key
            path, e.g. the flow beside the pump; a knob of every page which
            shows the figure, as `knobs`.
    """

    model_config = _CONFIG

    svg: _Text
    title: _Text
    credit: str = ""
    panels: Mapping[str, tuple[str, ...]]
    knobs: Mapping[str, tuple[str, ...]] = {}
    values: Mapping[str, str] = {}

    @model_validator(mode="after")
    def _check_figure(self) -> Self:
        """Check the size of the drawing.

        Raises:
            ValueError: naming the limit, for a drawing above
                `MAX_FIGURE_BYTES`, naming the key, for a key which selects a
                panel twice, and naming the element, the attribute and the
                reason, for a binding of the drawing to a knob which is no
                binding of `sbmlsim.panel_drawing.DRAWING_BINDINGS` or whose
                value does not parse (`sbmlsim.panel_drawing.check_drawing`).
        """
        size = len(self.svg.encode("utf-8"))
        if size > MAX_FIGURE_BYTES:
            raise ValueError(
                f"The figure of an app is {size} bytes; the limit of an inline "
                f"figure is {MAX_FIGURE_BYTES // 1024} KiB ({MAX_FIGURE_BYTES} "
                f"bytes), so an app draws a simplified figure."
            )
        check_drawing(self.svg)
        for key, selected in self.panels.items():
            twice = sorted({id_ for id_ in selected if selected.count(id_) > 1})
            if twice:
                raise ValueError(
                    f"The figure of an app selects the panels {twice} twice at "
                    f"'{key}'; a part selects a panel once."
                )
        for key, opened in self.knobs.items():
            twice = sorted({id_ for id_ in opened if opened.count(id_) > 1})
            if twice:
                raise ValueError(
                    f"The figure of an app opens the knobs {twice} twice at "
                    f"'{key}'; a region opens a knob once."
                )
            if not opened:
                raise ValueError(
                    f"The region '{key}' of the figure of an app opens no knob."
                )
        return self

    def region_knobs(self) -> set[str]:
        """Get the knob ids the regions of the figure open or print, each once."""
        return {
            *(knob for opened in self.knobs.values() for knob in opened),
            *self.values.values(),
        }


class PageScan(BaseModel):
    """A knob of a page a reader may scan: every panel draws a curve per value.

    While a reader scans the knob, every panel of the page which declares it
    draws each of its curves once per value of the scan, coloured by the value
    on one colour scale of the page, and every other knob stays live: a change
    of one runs the scan again. A panel runs the values of the scan as one
    request, a grid of these values over the knob
    (`sbmlsim.serve.payload.SimulateRequest.grid`), so the panels of a page
    which run one simulation share one run of them. A map panel runs them as
    one grid as well and shows one value at a time, the curves of its zones
    every value; a live figure, which runs one state, shows one value.

    The values are declared as they are or worked out of the knob: its stops,
    the choices of a choice knob or the named stops of a range knob, or a
    count of points over its range (`Knob.values`). The knob is a knob of the
    page, one the shell of the page owns, and every value is a value of it in
    every part of the page which declares it, which is checked where the models
    of a service are registered (`sbmlsim.serve.runner.ModelRegistry.of`) and
    not here, since the panels are read from the SBML of the model; the values
    of the stops and of the points are resolved there as well
    (`PageScan.resolved`), so a shell reads the values of a scan and never the
    rule which gave them.

    Attributes:
        knob: the id of the knob, a knob some part of the page declares.
        values: the values of the scan, in the unit of the knob and in the
            order their curves are drawn and coloured, at least two and at
            most `MAX_SCAN_VALUES`, each once; none for the stops of the knob
            or the `points` over its range.
        points: the count of points over the range of a range knob, from its
            `min` to its `max` as a grid over it runs them (`Knob.values`), at
            least two and at most `MAX_SCAN_VALUES`; `None` for `values` or
            for the stops of the knob.
        on: whether the page opens with the scan on; at most one scan of a
            page is, and none means a reader switches a scan on.
    """

    model_config = _CONFIG

    knob: str
    values: tuple[_Number, ...] = Field(default=(), max_length=MAX_SCAN_VALUES)
    points: int | None = Field(default=None, ge=2, le=MAX_SCAN_VALUES)
    on: bool = False

    @model_validator(mode="after")
    def _check_scan(self) -> Self:
        """Check the knob id and the values of the scan.

        Raises:
            ValueError: naming the knob, for an id which is no `SId`, for both
                `values` and `points`, for a single value and for a value
                given twice.
        """
        if _SID.fullmatch(self.knob) is None:
            raise ValueError(
                f"The knob '{self.knob}' of a scan of a page is no SId: a scan "
                f"names the id of a knob of the page."
            )
        if self.values and self.points is not None:
            raise ValueError(
                f"The scan of the knob '{self.knob}' declares its values and "
                f"{self.points} points; a scan declares one of them, or neither "
                "for the stops of the knob."
            )
        if len(self.values) == 1:
            raise ValueError(
                f"The scan of the knob '{self.knob}' declares the one value "
                f"{self.values[0]}; a scan draws a curve per value, of two or more."
            )
        twice = sorted(value for value, n in Counter(self.values).items() if n > 1)
        if twice:
            raise ValueError(
                f"The scan of the knob '{self.knob}' declares the values {twice} "
                "twice; a scan draws one curve per value."
            )
        return self

    def resolved(self, knob: Knob) -> PageScan:
        """Get the scan with the values it runs, worked out of its knob.

        Args:
            knob: the declaration of the knob of the scan, the one every part
                of the page which declares it declares alike.

        Returns:
            The scan of the same knob and `on` with its `values`: the declared
            ones, the `points` over the range of the knob (`Knob.values`), or
            the stops of the knob, the choices of a choice knob and the named
            stops of a range knob in the order the knob declares them.

        Raises:
            ValueError: naming the knob, for a knob of another id, for points
                over a choice knob, which is its choices, for the stops of a
                knob of fewer than two, and for more stops than
                `MAX_SCAN_VALUES`.
        """
        if knob.id != self.knob:
            raise ValueError(
                f"The scan of the knob '{self.knob}' is resolved with the knob "
                f"'{knob.id}'."
            )
        if self.values:
            return self
        if self.points is not None:
            if knob.kind == "choice":
                raise ValueError(
                    f"The scan of the choice knob '{self.knob}' declares "
                    f"{self.points} points; a scan of a choice knob is over "
                    "its choices, which a scan declares no points for."
                )
            values = knob.values(self.points)
        else:
            values = tuple(choice.value for choice in knob.choices)
            if len(values) < 2:
                raise ValueError(
                    f"The scan of the knob '{self.knob}' declares no values and "
                    f"the knob has {len(values)} stops; a scan of a knob "
                    "without two stops declares its values or its points."
                )
            if len(values) > MAX_SCAN_VALUES:
                raise ValueError(
                    f"The scan of the knob '{self.knob}' is over its "
                    f"{len(values)} stops, more than the {MAX_SCAN_VALUES} "
                    "values of a scan; it declares its values."
                )
        return PageScan(knob=self.knob, values=values, on=self.on)


class AppPage(BaseModel):
    """One page of the app of a model: a title and the panels it shows.

    Attributes:
        id: the id of the page, an SBML `SId` (`_SID`): the id a link of the
            app names, so it is no path and no text which has to be escaped.
        title: the page as it is shown, its entry in the navigation; it is not
            empty.
        panels: the ids of the panels of the page, in the order they are
            shown; at least one and every one once. A panel id is a panel, a
            map panel or a live figure the model declares (`PagePart`), which is checked where the models of a service are
            registered (`sbmlsim.serve.runner.ModelRegistry.of`) and not here,
            see the module.
        scenarios: the named states of the knobs of the page a reader picks
            from, in the order they are shown, e.g. example patients; none
            without, and no two of one id. A knob a scenario names is one
            control of the page, see `Scenario`.
        size: the size of the panels of the page: `regular`, or `small` for a
            page of many readouts side by side, e.g. one small panel per
            output of a model under the knobs the page shares; how a renderer
            draws a size is its own, see sbmlsim-web.
        figure: whether the page shows the figure of the app
            (`App.figure`), by which a reader picks the panels of `shown`.
        shown: the panels of the page which are shown from the start, a subset
            of `panels` in any order; none means the page lists them and a
            reader picks them from the figure.
        scan: the knobs of the page a reader may scan, one at a time, in the
            order a shell offers them, each knob once and at most `MAX_KNOBS`,
            at most one of them `on`; an empty one for a page without a
            scan, see `PageScan`.
        controls: where a page which shows the figure draws the controls of
            the knobs of its regions (`AppFigure.knobs`): `both`, the default,
            on the regions of the drawing and in a card of the controls of
            every knob the shell of the page owns beside the drawing, one
            state, so a page is an explorer whose settings are in view;
            `figure` on the regions alone, the card keeping the knobs no
            region opens; `knobs` in the card alone, the drawing opening no
            knob. How a renderer lays the card out is its own, see
            sbmlsim-web. A page without the figure keeps the default, since
            it has no regions.
    """

    model_config = _CONFIG

    id: str
    title: str
    panels: tuple[str, ...]
    scenarios: tuple[Scenario, ...] = ()
    size: Literal["regular", "small"] = "regular"
    figure: bool = False
    shown: tuple[str, ...] = ()
    scan: tuple[PageScan, ...] = Field(default=(), max_length=MAX_KNOBS)
    controls: Literal["both", "figure", "knobs"] = "both"

    @model_validator(mode="after")
    def _check_page(self) -> Self:
        """Check the id, the title and the panels of the page.

        Raises:
            ValueError: naming the id, for an id which is no `SId`; naming the
                page, for an empty title and for a page without a panel;
                naming the ids, for a panel the page lists or shows twice,
                for two scenarios of one id and for two scans of one knob;
                naming the page, for `shown` without `figure`, for
                `controls` other than `both` without `figure` and for more
                than one scan `on`.
        """
        if _SID.fullmatch(self.id) is None:
            raise ValueError(
                f"The id '{self.id}' of a page of an app is no SId: the id of a "
                f"page is a letter or '_' and then letters, digits and '_', e.g. "
                f"'renal', and never a path."
            )
        if not self.title.strip():
            raise ValueError(f"The page '{self.id}' of an app needs its title.")
        if not self.panels:
            raise ValueError(f"The page '{self.id}' of an app needs a panel.")
        panels = list(self.panels)
        twice = sorted({panel for panel in panels if panels.count(panel) > 1})
        if twice:
            raise ValueError(
                f"The page '{self.id}' of an app shows the panels {twice} twice; "
                "a page shows a panel once."
            )
        ids = [scenario.id for scenario in self.scenarios]
        twice = sorted({id_ for id_ in ids if ids.count(id_) > 1})
        if twice:
            raise ValueError(
                f"The page '{self.id}' of an app declares the scenarios {twice} "
                "twice; a reader picks a scenario of a page by its id."
            )
        shown = list(self.shown)
        twice = sorted({panel for panel in shown if shown.count(panel) > 1})
        if twice:
            raise ValueError(
                f"The page '{self.id}' of an app shows the panels {twice} "
                "twice; a page shows a panel once."
            )
        if self.shown and not self.figure:
            raise ValueError(
                f"The page '{self.id}' of an app sets `shown` without `figure`; "
                "`shown` is the panels picked from the figure of the page."
            )
        if self.controls != "both" and not self.figure:
            raise ValueError(
                f"The page '{self.id}' of an app sets `controls` to "
                f"'{self.controls}' without `figure`; `controls` places the "
                "controls of the knobs of the regions of the figure of the page."
            )
        unlisted = sorted(set(self.shown) - set(self.panels))
        if unlisted:
            raise ValueError(
                f"The page '{self.id}' of an app shows the panels {unlisted} "
                f"which it does not list; every panel of `shown` is one of its "
                f"`panels`."
            )
        knobs = [scan.knob for scan in self.scan]
        twice = sorted({knob for knob in knobs if knobs.count(knob) > 1})
        if twice:
            raise ValueError(
                f"The page '{self.id}' of an app declares the scans of the knobs "
                f"{twice} twice; a page scans a knob over one set of values."
            )
        on = [scan.knob for scan in self.scan if scan.on]
        if len(on) > 1:
            raise ValueError(
                f"The page '{self.id}' of an app opens with the scans {on} on; a "
                "page scans one knob at a time."
            )
        return self


class AppVariant(BaseModel):
    """One variant of the model a reader of the app switches to.

    Attributes:
        id: the id of the variant, a variant of the project
            (`sbmlsim.project.Project.variants`), which is checked where the
            models of a service are registered
            (`sbmlsim.serve.runner.ModelRegistry.of`) and not here, see the
            module; an SBML `SId` (`_SID`).
        label: the variant as it is shown, e.g. `"renal impairment"`; it is
            not empty.
        scenarios: the scenarios of a page of the app in this variant, by the
            id of the page, which replace the ones the page declares
            (`AppPage.scenarios`) wherever a page has an entry; a page without
            one keeps its own. The builds of a model may offer different stops
            of a knob, e.g. the renal function of the studies of each build,
            so a scenario of a study of one build is no state of the other and
            was shown on its page all the same (#524). A page id must be a
            page of the app and the scenarios of a page must have distinct
            ids, which `App._check_app` checks, and every knob and value is
            checked against the panels of that variant where the models of a
            service are registered (`sbmlsim.serve.runner.ModelRegistry.of`).
    """

    model_config = _CONFIG

    id: str
    label: str
    scenarios: dict[str, tuple[Scenario, ...]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_variant(self) -> Self:
        """Check the id and the label of the variant.

        Raises:
            ValueError: naming the id, for an id which is no `SId`, and for an
                empty label.
        """
        if _SID.fullmatch(self.id) is None:
            raise ValueError(
                f"The id '{self.id}' of a variant of an app is no SId: the id of a "
                f"variant is a letter or '_' and then letters, digits and '_', "
                f"e.g. 'renal', and never a path."
            )
        if not self.label.strip():
            raise ValueError(f"The variant '{self.id}' of an app needs its label.")
        return self


class App(BaseModel):
    """The app of a model: the pages of its panels, see the module.

    Attributes:
        title: the title of the app, the model as it is shown; it is not empty.
        subtitle: what the model is, shown below the title.
        pages: the pages of the app, in the order they are shown; at least
            one, and no two of them share an id.
        variants: the variants of the model a reader switches between, in the
            order they are shown; none means the default variant of the
            project alone.
        citation: the citation of the model, shown in the provenance footer of
            a page; free text, e.g. `"König et al. (2026)"`, and for a released
            model the citation of its release,
            `sbmlsim.release.settings.ReleaseSettings.citation(markdown=False)`.
        doi: the DOI of the model, shown in that footer; free text, `None`
            (also for an empty text) for a model without one, which shows no
            DOI line, e.g. the `doi` of release settings of a model which has
            not been released yet. The payload carries it as an empty text.
        licenses: the licenses of the model and its data, shown in that
            footer; free text, e.g. `("CC BY-SA 4.0",)`.
        figure: the figure of the model a page shows (`AppPage.figure`); none
            without.
        information_figure: a static figure of the model the information
            view of the app shows, e.g. the overview of the model its factory
            writes: the path of an SVG file relative to the root of the
            project (`sbmlsim.project.Project.root`), POSIX and below it, at
            most `MAX_INFORMATION_FIGURE_BYTES`; none without. The declaration
            carries the path; the service reads the file where it registers
            the model and answers the app with the drawing as a data URL
            (`sbmlsim.serve.payload.AppResponse.information_figure`).
    """

    model_config = _CONFIG

    title: str
    subtitle: str = ""
    pages: tuple[AppPage, ...]
    variants: tuple[AppVariant, ...] = ()
    citation: str = ""
    doi: _Doi = None
    licenses: tuple[str, ...] = ()
    figure: AppFigure | None = None
    information_figure: str | None = None

    @field_validator("information_figure")
    @classmethod
    def _check_information_figure(cls, path: str | None) -> str | None:
        """Check that the information figure is an SVG file below the root.

        Raises:
            ValueError: for a path which is empty, absolute, which leaves the
                root with `..` or which names no `.svg` file.
        """
        if path is None:
            return None
        posix = PurePosixPath(path)
        if (
            not path.strip()
            or posix.is_absolute()
            or PureWindowsPath(path).is_absolute()
            or ".." in posix.parts
            or posix.suffix.lower() != ".svg"
        ):
            raise ValueError(
                f"The information figure '{path}' of an app is no path of an SVG "
                f"file relative to the root of the project and below it, e.g. "
                f"'models/overview.svg'."
            )
        return path

    @model_validator(mode="after")
    def _check_app(self) -> Self:
        """Check the title, the pages and the variants of the app.

        Raises:
            ValueError: for an empty title and for an app without a page;
                naming the ids, for two pages or two variants of one id and
                for a panel the figure selects which no page lists and for a
                page which shows a figure the app does not have.
        """
        if not self.title.strip():
            raise ValueError("An app needs its title.")
        if not self.pages:
            raise ValueError("An app needs a page, which is a list of its panels.")
        parts: tuple[tuple[str, list[str]], ...] = (
            ("pages", [page.id for page in self.pages]),
            ("variants", [variant.id for variant in self.variants]),
        )
        for kind, ids in parts:
            twice = sorted({id_ for id_ in ids if ids.count(id_) > 1})
            if twice:
                raise ValueError(
                    f"The {kind} of the app '{self.title}' declare {twice} twice; "
                    "an id is the one a reader of the app names."
                )
        if self.figure is None:
            bare = [page.id for page in self.pages if page.figure]
            if bare:
                raise ValueError(
                    f"The pages {bare} of the app '{self.title}' show the "
                    "figure, which the app does not declare."
                )
        else:
            known = {panel for page in self.pages for panel in page.panels}
            for key, selected in self.figure.panels.items():
                unknown = sorted(set(selected) - known)
                if unknown:
                    raise ValueError(
                        f"The figure of the app '{self.title}' selects the "
                        f"panels {unknown} at '{key}' which no page of the app "
                        f"lists; a figure selects panels of its pages."
                    )
        known_pages = {page.id for page in self.pages}
        for variant in self.variants:
            unknown_pages = sorted(set(variant.scenarios) - known_pages)
            if unknown_pages:
                raise ValueError(
                    f"The variant '{variant.id}' of the app '{self.title}' "
                    f"declares the scenarios of the pages {unknown_pages}, "
                    f"which the app does not have; its pages are "
                    f"{sorted(known_pages)}."
                )
            for page_id, scenarios in variant.scenarios.items():
                ids = [scenario.id for scenario in scenarios]
                twice = sorted({one for one in ids if ids.count(one) > 1})
                if twice:
                    raise ValueError(
                        f"The variant '{variant.id}' of the app '{self.title}' "
                        f"declares the scenarios {twice} of the page "
                        f"'{page_id}' twice; an id is the one a reader names."
                    )
        return self

    def check_figure_knobs(self, page_knobs: Mapping[str, AbstractSet[str]]) -> None:
        """Check that every knob of a region of the figure is a knob of its pages.

        A region of the figure opens knobs and prints the value of one
        (`AppFigure.knobs`, `AppFigure.values`) on every page which shows the
        figure, so each of them is a knob some part of each such page
        declares. The panels of a model are read from its SBML, so the knobs
        of a page are given here by the caller, see
        `sbmlsim.serve.runner.ModelRegistry.of`.

        Args:
            page_knobs: the knob ids the parts of every page declare, by the id
                of the page.

        Raises:
            ValueError: naming the region, the knob, the page and its knobs,
                for a knob of a region which a page that shows the figure does
                not declare.
        """
        for page_id, key, knob in self.figure_regions():
            known = page_knobs.get(page_id, set())
            if knob not in known:
                raise ValueError(
                    f"The region '{key}' of the figure of the app '{self.title}' "
                    f"names the knob '{knob}', which no part of the page "
                    f"'{page_id}' declares; its knobs are {sorted(known)}."
                )

    def figure_regions(self) -> list[tuple[str, str, str]]:
        """Get the knobs the regions of the figure open or print on every page.

        A region opens knobs and prints the value of one (`AppFigure.knobs`,
        `AppFigure.values`) on every page which shows the figure
        (`AppPage.figure`): the one walk of these pairs, which
        `check_figure_knobs` and the checks of the service
        (`sbmlsim.serve.runner`) read.

        Returns:
            The id of the page, the key of the region and the id of the knob,
            the pages in their order and on each the knobs the regions open,
            then the knobs they print; none for an app without a figure.
        """
        if self.figure is None:
            return []
        regions = [
            *(
                (key, knob)
                for key, opened in self.figure.knobs.items()
                for knob in opened
            ),
            *self.figure.values.items(),
        ]
        return [
            (page.id, key, knob)
            for page in self.pages
            if page.figure
            for key, knob in regions
        ]

    def scenarios_of(
        self, variant: str | None = None
    ) -> dict[str, tuple[Scenario, ...]]:
        """Get the scenarios of every page of the app in a variant.

        The one place a scenario of a variant is resolved, which the service
        delivers (`sbmlsim.serve.payload.AppResponse.of`) and checks
        (`sbmlsim.serve.runner.ModelRegistry.of`) through: the scenarios the
        variant declares for a page, else the ones of the page itself, see
        `AppVariant.scenarios` (#524).

        Args:
            variant: the id of the variant, the one a request names; `None` or
                a variant the app does not name gives the pages their own.

        Returns:
            The scenarios by the id of the page, every page of the app once,
            in the order of the pages.
        """
        overrides: Mapping[str, tuple[Scenario, ...]] = next(
            (one.scenarios for one in self.variants if one.id == variant), {}
        )
        return {page.id: overrides.get(page.id, page.scenarios) for page in self.pages}


def app_payload(app: App) -> dict[str, Any]:
    """Get the `app/1` payload of the app of a model, the shape a shell sees.

    Args:
        app: the app.

    Returns:
        The payload: its `contract`, the texts of the app, its `pages` with
        their scenarios, its `variants` and the `citation`, the `doi` and the
        `licenses` of the provenance footer, its `figure`, `None` without, and
        the path of its `information_figure`, `None` without.
        Plain JSON values only, no object of this package, see
        `app_from_payload`.
    """
    return {
        "contract": APP_CONTRACT,
        "title": app.title,
        "subtitle": app.subtitle,
        "pages": [page.model_dump(mode="json") for page in app.pages],
        "variants": [variant.model_dump(mode="json") for variant in app.variants],
        "citation": app.citation,
        "doi": app.doi or "",
        "licenses": list(app.licenses),
        "figure": None if app.figure is None else app.figure.model_dump(mode="json"),
        "information_figure": app.information_figure,
    }


def app_from_payload(payload: Mapping[str, Any]) -> App:
    """Read the app of an `app/1` payload, the inverse of `app_payload`.

    Args:
        payload: the payload.

    Returns:
        The app.

    Raises:
        ContractError: for a payload of another contract version.
        pydantic.ValidationError: for a payload which declares no app, naming
            the field which is wrong or unknown.
    """
    contract = payload.get("contract")
    if contract != APP_CONTRACT:
        raise ContractError(
            f"The payload is of the contract {contract!r} and not of {APP_CONTRACT!r}."
        )
    return App.model_validate(
        {key: value for key, value in payload.items() if key != "contract"}
    )
