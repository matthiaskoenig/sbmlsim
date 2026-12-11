"""The interactive panels of a model in an annotation of its SBML.

A panel (`sbmlsim.panel`) belongs to the model and not to a python checkout, so
it is declared as an element of the annotation of the `<model>` element, in the
namespace `PANEL_NS`, and travels with the SBML and with the COMBINE archive of
a release:

    <annotation>
      <panels xmlns="https://sbmlsim.org/ns/panel/2">
        <panel id="renal" title="Renal impairment" subtitle="hctz, single oral dose" xLabel="time after the dose" yLabel="plasma concentration" yMax="2" xMax="24">
          <simulation variant="hctz_body" end="1440" points="200" xUnit="hr">
            <preinit target="BW" value="75"/>
            <derived target="f_renal_function" formula="min(crcl / 110, 1)"/>
            <dosing target="PODOSE_hctz" dose="dose" interval="interval" duration="days"/>
            <uncertainty draws="16" maxDraws="64" level="0.9" seed="0"/>
          </simulation>
          <knob id="dose" target="PODOSE_hctz" label="dose" unit="mg" kind="range" min="12.5" max="100" steps="9" default="25"/>
          <knob id="crcl" label="creatinine clearance" unit="ml/min" kind="range" min="10" max="150" steps="8" default="110">
            <option label="normal" value="110"/>
            <option label="severe impairment" value="20"/>
          </knob>
          <curve id="[Cve_hctz]" label="hctz, plasma" unit="uM" scale="linear"/>
          <data id="vormfelde2006" label="Vormfelde 2006" curve="[Cve_hctz]" dataset="Vormfelde2006_Fig2" x="time" y="mean" yerr="mean_sd" conversion="1/(297.7 g/mole)">
            <select column="label" value="hctz25"/>
            <at knob="crcl" value="110"/>
          </data>
          <band low="0.5" high="1.5" label="reference range"/>
        </panel>
      </panels>
    </annotation>

An attribute is the field of the object of `sbmlsim.panel` it carries, with the
exceptions `xLabel` for `x_label`, `yLabel` for `y_label`, `yMin`, `yMax` and
`xMax` for the limits of the axes `y_min`, `y_max` and `x_max` and `xUnit` for
`x_unit`, which are camel case; an attribute which is not set means the default
of its field, e.g. an axis without a limit or a knob without a target, which is
an input of the formulas of the derived targets alone. The `end` of the
simulation is in the time unit of the model (a day of a model of minutes above)
and `xUnit` is the unit its time axis is delivered in. The `option` children of
a knob are its `choices`, the choices of a knob of the kind `choice` and the
named stops of one of the kind `range`, the `preinit` children of the
simulation are its `preinit`, its `derived` children its `derived`, each of a
`target` and its `formula`, its `dosing` children its `dosing`, each of a
`target`, the knob of its `dose`, of its `interval` and of its `duration`
(optional), its `steadyState` child the steady state it starts from (`absoluteTolerance`,
`relativeTolerance` and `maxTime`, an attribute not set the default; `timeShift`
of the simulation is its `time_shift`, not written for 0, and `seed` its `seed`,
not written without one), its `uncertainty` child the band of the draws of the parameters of
the model (`maxDraws` for `max_draws`), the `select` children of a series of
the data are its `sel`, the rows of its dataset, each of them of a `column` and
a `value` or of a `column` and `missing="true"`, the rows whose column has no
value (a `None` of `sel`, `SELECT_MISSING`), and its `at` children are its
`at`, the state of the knobs it was measured under, each of them of a `knob`
and a `value`. The `band` children of a panel are its `bands`, each of a
`low`, a `high` and a `label`. The `icon` of a knob is the icon a renderer
draws left of its label, one of `KNOB_ICONS`, not written for a knob without
one; a name which is none of them is a problem of the part of the knob. The `dataset` of a series is the
id of a figure or a table of a study and no path, its `curve` is the curve of
the panel it belongs under, whose unit it is delivered in, and its `conversion`
is a quantity its values are multiplied by, the molecular weight of a substance
above. The tables `_PANEL_ATTRIBUTES`, `_SIMULATION_ATTRIBUTES`,
`_KNOB_ATTRIBUTES`, `_CHOICE_ATTRIBUTES`, `_CURVE_ATTRIBUTES`,
`_DATA_ATTRIBUTES` and `_BAND_ATTRIBUTES` own these names, so the reader and
the writer cannot disagree: `panels_from_sbml` reads the annotation,
`panels_to_annotation` and `write_panels` write it, each the inverse of the
other for every field.

The `panels` element holds the map panels (`<map>`, `sbmlsim.panel.MapPanel`)
and the live figures (`<figure>`, `sbmlsim.panel.ExperimentFigure`) of a model
next to its panels, all of one namespace of ids. A `map` carries its
`simulation` and `knob` children as a panel does, its `geometry` with a
`polygon` per id of its rings (`ring` children, whose `points` are `x,y` pairs
separated by spaces), its `outline` rings and its `mark` children, a `readout`
per readout (its `targets` separated by spaces and its `scale` a child with
`stop` children of a `position` and a `color`) and a `zoneCurve` per template
of the curves of a zone; a `figure` names the experiment and the figure it
refers to and carries its `knob` children. A simulation which starts elsewhere
than at 0 carries `start`, and its timed changes are `change` children of a
`time`, a `target` and a `value` or a `formula`, with an `at` child of a `knob`
and a `value` per knob of the state a change belongs to; a curve, a
`zoneCurve` and a `readout` of a linear conversion carry it as a `conversion`
child of a `factor`, an `offset` and a `unit`; a simulation from 0 writes no `start`, so
the annotation of a panel of before is the one it was, and an output other
than the grid is its `output`, the times of the output `times` its `times`
separated by spaces.

A text which is empty is no attribute either, because libsbml does not write
one, and is read back as the default of its field: the default of `subtitle`
and of `yLabel` is empty, and every other text of a declaration is refused
empty where it is declared (`sbmlsim.panel`), so it never reaches the
annotation; `write_panels` reads the annotation back before it writes the SBML
and refuses a panel which does not read back as itself.

The reader is strict: an element or an attribute of the namespace which the
annotation does not have (`_SCHEMA`), e.g. `timeshift` for `timeShift`, is a
problem of its panel which names it and not a field left at its default, so a
typo never gives a panel another simulation and the next field of the
annotation is not read by a reader which does not know it. The namespace is
versioned with what an element means, a version line of its own beside the
wire contract of a panel (`sbmlsim.panel.CONTRACT`, `panel/2` as well): the
namespace `ns/panel/2` added `steadyState`, `timeShift` and `missing="true"`
(and later the `band` children of a panel, which an older reader of
`ns/panel/2` reports as a problem of their panel), and an annotation of
`ns/panel/1` (`OLD_PANEL_NS`) is refused as a problem of every part it
declares, which says to run the factory of the model again; a reader of
`ns/panel/1` does not find the annotation of `ns/panel/2` and reads no panels
instead of other curves.

`panels_from_sbml` never raises for a panel it cannot read: it reports every
such panel as a `PanelProblem` and reads the others, so one malformed panel
does not take the model down. The element is read and written with libsbml
alone, so neither a simulator nor a project is imported. `read_panels` reads
the panels together with the entities of the model a target of a panel may
name (`ModelPanels`), in the one reading of the SBML a project keeps per
variant, so the service checks the targets of the panels when it starts
without loading a model.

A `population` (`sbmlsim.panel.PopulationPanel`) carries its `simulation` and
`knob` children as a panel does (a knob whose value may be unknown is written
`optional="true"`, and only then), one `sample` of the `n` and the `seed` of
its virtual patients with the draws they come from as children, one `scan` of
the `knob` and its `values` separated by spaces, a `scalar` per scalar (`id`,
`formula`, `unit`, `label`), and a `boxPlot` (`scalar`, `yLabel`, `yMin`,
`yMax`) or a `histogram` (`draw`, `bins`, `xLabel`) per plot, in the order of
the plots. The children of the `sample` are the distributions `normal` (`name`,
`mean`, `sd`), `lognormal` (`name`, `s`, `scale`) and `multivariateNormal`
(`names` separated by spaces and, for a table per class of a knob, its `knob`
and the `edges` of its classes, with a `table` child per class of a `mean` and
a row-major `covariance`, both separated by spaces), a `measured` (`name`,
`value`, `cv`) per quantity known with an error and a `target` (`target`,
`formula`) per target of the model. These are the only distributions: another
element has no closed-form transform of standard normals and is a problem of
its population which names the three. The parameters of a distribution are
numbers or formulas of the knobs, a formula which is a number being that
number; every number is the repr of its double. Two `sample` or two `scan`
children are a problem. The attributes are the tables `_POPULATION_ATTRIBUTES`,
`_SCALAR_ATTRIBUTES`, `_BOX_PLOT_ATTRIBUTES` and `_HISTOGRAM_ATTRIBUTES`.
"""

import logging
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Final
from xml.sax.saxutils import quoteattr

import libsbml

from sbmlsim.panel import (
    CONTRACT,
    MAP_CONTRACT,
    POPULATION_CONTRACT,
    Choice,
    ColorScaleSpec,
    DrawHistogram,
    ExperimentFigure,
    Knob,
    LinearConversion,
    MapMark,
    MapPanel,
    MapReadout,
    Panel,
    PanelBand,
    PanelChange,
    PanelCurve,
    PanelData,
    PanelPopulation,
    PanelScalar,
    PanelScanAxis,
    PanelSimulation,
    PanelSteadyState,
    PanelUncertainty,
    PopulationPanel,
    ScalarBoxPlot,
    map_from_payload,
    panel_from_payload,
    population_from_payload,
)
from sbmlsim.population import LogNormal, MultivariateNormal, Normal

logger = logging.getLogger(__name__)

__all__ = [
    "OLD_PANEL_NS",
    "PANEL_NS",
    "ModelPanels",
    "PanelProblem",
    "panels_from_sbml",
    "panels_to_annotation",
    "read_panels",
    "write_panels",
]

#: the namespace of the annotation of the panels, the version of its XML
PANEL_NS: Final = "https://sbmlsim.org/ns/panel/2"
#: the namespaces of the annotations of an earlier sbmlsim, which `read_panels`
#: refuses: `panel/1` had no `steadyState` and no `timeShift` and selected no
#: missing values, which a reader of `panel/1` would ignore and draw other
#: curves without an error, so their meaning changed with `panel/2`
OLD_PANEL_NS: Final = ("https://sbmlsim.org/ns/panel/1",)

#: the element of the annotation which carries the panels
PANELS_ELEMENT: Final = "panels"
#: the element of one panel
PANEL_ELEMENT: Final = "panel"
#: the element of the simulation of a panel
SIMULATION_ELEMENT: Final = "simulation"
#: the element of one value of the pre-initialization of the simulation
PREINIT_ELEMENT: Final = "preinit"
#: the element of one derived target of the simulation and its formula
DERIVED_ELEMENT: Final = "derived"
#: the element of one dosing protocol of the simulation
DOSING_ELEMENT: Final = "dosing"
#: the element of the uncertainty of the simulation, the band of its draws
UNCERTAINTY_ELEMENT: Final = "uncertainty"
#: the element of the steady state the simulation starts from, its attributes
#: the tolerances and the horizon of the search
STEADY_STATE_ELEMENT: Final = "steadyState"
#: the element of one knob of a panel
KNOB_ELEMENT: Final = "knob"
#: the element of one choice of a knob of the kind `choice` or one named stop
#: of a knob of the kind `range`
OPTION_ELEMENT: Final = "option"
#: the element of one curve of a panel
CURVE_ELEMENT: Final = "curve"
#: the element of one series of the study data of a panel
DATA_ELEMENT: Final = "data"
#: the element of one column which selects the rows of such a series
SELECT_ELEMENT: Final = "select"
#: the attribute of such an element which selects the rows whose column has no
#: value, `missing="true"`, a `None` of `sbmlsim.panel.PanelData.sel`
SELECT_MISSING: Final = "missing"
#: the element of one knob of the state such a series was measured under
AT_ELEMENT: Final = "at"
#: the element of one reference band of the value axis of a panel
BAND_ELEMENT: Final = "band"
#: the element of one timed change of the simulation
CHANGE_ELEMENT: Final = "change"
#: the element of the linear conversion of a curve, a template of the curves
#: of a zone or a readout
CONVERSION_ELEMENT: Final = "conversion"
#: the element of one map panel
MAP_ELEMENT: Final = "map"
#: the element of the geometry of a map panel
GEOMETRY_ELEMENT: Final = "geometry"
#: the element of one polygon of a geometry, its rings the `ring` children
POLYGON_ELEMENT: Final = "polygon"
#: the element of one ring of a polygon, its `points` the `x,y` pairs
RING_ELEMENT: Final = "ring"
#: the element of one ring of the outline of a geometry
OUTLINE_ELEMENT: Final = "outline"
#: the element of one mark of a geometry
MARK_ELEMENT: Final = "mark"
#: the element of one readout of a map panel
READOUT_ELEMENT: Final = "readout"
#: the element of the colour scale of a readout
SCALE_ELEMENT: Final = "scale"
#: the element of one stop of a colour scale
STOP_ELEMENT: Final = "stop"
#: the element of one template of the curves of a zone of a map panel
ZONE_CURVE_ELEMENT: Final = "zoneCurve"
#: the element of one live figure, a figure of an experiment
FIGURE_ELEMENT: Final = "figure"
#: the element of one population panel
POPULATION_ELEMENT: Final = "population"
#: the elements a `panels` element holds, each one part of the model
PART_ELEMENTS: Final = (PANEL_ELEMENT, MAP_ELEMENT, FIGURE_ELEMENT, POPULATION_ELEMENT)
#: the element of the draws of a population panel, its `n` and its `seed`
SAMPLE_ELEMENT: Final = "sample"
#: the elements of the distributions of a population, in the names of their
#: classes: a normal, a log-normal and a multivariate normal, the only ones
#: with a closed-form transform of standard normals
NORMAL_ELEMENT: Final = "normal"
LOGNORMAL_ELEMENT: Final = "lognormal"
MULTIVARIATE_ELEMENT: Final = "multivariateNormal"
#: the element of the mean and covariance of a multivariate normal
TABLE_ELEMENT: Final = "table"
#: the element of a quantity which is known with an error
MEASURED_ELEMENT: Final = "measured"
#: the element of the formula of a target of a population
TARGET_ELEMENT: Final = "target"
#: the element of the scan of a population panel
SCAN_ELEMENT: Final = "scan"
#: the element of a scalar of a population panel
SCALAR_ELEMENT: Final = "scalar"
#: the element of a box plot of a scalar
BOX_PLOT_ELEMENT: Final = "boxPlot"
#: the element of a histogram of a draw
HISTOGRAM_ELEMENT: Final = "histogram"

#: the fields of a panel by the attribute which carries them
_PANEL_ATTRIBUTES: Final = {
    "id": "id",
    "title": "title",
    "subtitle": "subtitle",
    "xLabel": "x_label",
    "yLabel": "y_label",
    "yMin": "y_min",
    "yMax": "y_max",
    "xMax": "x_max",
    "pk": "pk",
}
#: the fields of the simulation of a panel, its `preinit` and its `derived`
#: are children
_SIMULATION_ATTRIBUTES: Final = {
    "variant": "variant",
    "start": "start",
    "end": "end",
    "points": "points",
    "xUnit": "x_unit",
    "output": "output",
    "timeShift": "time_shift",
    "seed": "seed",
}
#: the fields of the steady state of the simulation of a panel
_STEADY_STATE_ATTRIBUTES: Final = {
    "absoluteTolerance": "absolute_tolerance",
    "relativeTolerance": "relative_tolerance",
    "maxTime": "max_time",
}
#: the fields of the uncertainty of the simulation of a panel
_UNCERTAINTY_ATTRIBUTES: Final = {
    "draws": "draws",
    "maxDraws": "max_draws",
    "level": "level",
    "seed": "seed",
}
#: the fields of a knob, its `choices` are the `option` children
_KNOB_ATTRIBUTES: Final = {
    name: name
    for name in (
        "id",
        "label",
        "target",
        "unit",
        "kind",
        "min",
        "max",
        "steps",
        "default",
        "icon",
    )
}
#: the attributes of a knob the reader reads: `optional` is written as `true`
#: and only when it is, so the annotation of a knob of before is the one it was
_KNOB_READ: Final = {**_KNOB_ATTRIBUTES, "optional": "optional"}
#: the fields of the population panel
_POPULATION_ATTRIBUTES: Final = {name: name for name in ("id", "title", "subtitle")}
#: the fields of a scalar of a population panel
_SCALAR_ATTRIBUTES: Final = {name: name for name in ("id", "formula", "unit", "label")}
#: the fields of a box plot of a population panel
_BOX_PLOT_ATTRIBUTES: Final = {
    "scalar": "scalar",
    "yLabel": "y_label",
    "yMin": "y_min",
    "yMax": "y_max",
}
#: the fields of a histogram of a population panel
_HISTOGRAM_ATTRIBUTES: Final = {"draw": "draw", "bins": "bins", "xLabel": "x_label"}
#: the elements of the draws of a population, the ones a reader supports
_DISTRIBUTIONS: Final = (NORMAL_ELEMENT, LOGNORMAL_ELEMENT, MULTIVARIATE_ELEMENT)
#: the fields of one choice of a knob
_CHOICE_ATTRIBUTES: Final = {"label": "label", "value": "value"}
#: the fields of a curve
_CURVE_ATTRIBUTES: Final = {name: name for name in ("id", "label", "unit", "scale")}
#: the fields of a reference band of a panel
_BAND_ATTRIBUTES: Final = {name: name for name in ("low", "high", "label")}
#: the fields of a linear conversion
_CONVERSION_ATTRIBUTES: Final = {name: name for name in ("factor", "offset", "unit")}
#: the fields of a timed change, its `at` the `at` children
_CHANGE_ATTRIBUTES: Final = {
    name: name for name in ("time", "target", "value", "formula")
}
#: the fields of a map panel, its parts are children
_MAP_ATTRIBUTES: Final = {name: name for name in ("id", "title", "subtitle", "time")}
#: the fields of a readout of a map panel, its `targets` separated by spaces
#: and its `scale` a child
_READOUT_ATTRIBUTES: Final = {name: name for name in ("id", "label", "unit")}
#: the fields of a colour scale, its `stops` are children
_SCALE_ATTRIBUTES: Final = {
    name: name
    for name in ("name", "low", "high", "center", "log", "gamma", "start", "end")
}
#: the fields of a mark of a geometry
_MARK_ATTRIBUTES: Final = {name: name for name in ("x", "y", "label")}
#: the fields of a live figure, its `knobs` are children
_FIGURE_ATTRIBUTES: Final = {
    name: name for name in ("id", "title", "subtitle", "experiment", "figure", "points")
}
#: the fields of one series of the study data, its `sel` the `select` children
#: and its `at` the `at` children
_DATA_ATTRIBUTES: Final = {
    name: name
    for name in (
        "id",
        "label",
        "curve",
        "dataset",
        "x",
        "y",
        "yerr",
        "conversion",
        "unit",
    )
}

#: the elements of the annotation by their name: the attributes each one has
#: and the names of its children, which `_check_element` checks before an
#: element is read, so an element or an attribute the annotation does not have
#: is a problem and never a field left at its default
_SCHEMA: Final[dict[str, tuple[frozenset[str], frozenset[str]]]] = {
    PANEL_ELEMENT: (
        frozenset(_PANEL_ATTRIBUTES),
        frozenset(
            {
                KNOB_ELEMENT,
                CURVE_ELEMENT,
                DATA_ELEMENT,
                BAND_ELEMENT,
                SIMULATION_ELEMENT,
            }
        ),
    ),
    SIMULATION_ELEMENT: (
        frozenset({*_SIMULATION_ATTRIBUTES, "times"}),
        frozenset(
            {
                PREINIT_ELEMENT,
                DERIVED_ELEMENT,
                DOSING_ELEMENT,
                UNCERTAINTY_ELEMENT,
                STEADY_STATE_ELEMENT,
                CHANGE_ELEMENT,
            }
        ),
    ),
    PREINIT_ELEMENT: (frozenset({"target", "value"}), frozenset()),
    DERIVED_ELEMENT: (frozenset({"target", "formula"}), frozenset()),
    DOSING_ELEMENT: (
        frozenset({"target", "dose", "interval", "duration"}),
        frozenset(),
    ),
    UNCERTAINTY_ELEMENT: (frozenset(_UNCERTAINTY_ATTRIBUTES), frozenset()),
    STEADY_STATE_ELEMENT: (frozenset(_STEADY_STATE_ATTRIBUTES), frozenset()),
    CHANGE_ELEMENT: (frozenset(_CHANGE_ATTRIBUTES), frozenset({AT_ELEMENT})),
    AT_ELEMENT: (frozenset({"knob", "value"}), frozenset()),
    KNOB_ELEMENT: (frozenset(_KNOB_READ), frozenset({OPTION_ELEMENT})),
    OPTION_ELEMENT: (frozenset(_CHOICE_ATTRIBUTES), frozenset()),
    CURVE_ELEMENT: (frozenset(_CURVE_ATTRIBUTES), frozenset({CONVERSION_ELEMENT})),
    ZONE_CURVE_ELEMENT: (
        frozenset(_CURVE_ATTRIBUTES),
        frozenset({CONVERSION_ELEMENT}),
    ),
    CONVERSION_ELEMENT: (frozenset(_CONVERSION_ATTRIBUTES), frozenset()),
    BAND_ELEMENT: (frozenset(_BAND_ATTRIBUTES), frozenset()),
    DATA_ELEMENT: (
        frozenset(_DATA_ATTRIBUTES),
        frozenset({SELECT_ELEMENT, AT_ELEMENT}),
    ),
    SELECT_ELEMENT: (frozenset({"column", "value", SELECT_MISSING}), frozenset()),
    MAP_ELEMENT: (
        frozenset(_MAP_ATTRIBUTES),
        frozenset(
            {
                GEOMETRY_ELEMENT,
                READOUT_ELEMENT,
                KNOB_ELEMENT,
                SIMULATION_ELEMENT,
                ZONE_CURVE_ELEMENT,
            }
        ),
    ),
    GEOMETRY_ELEMENT: (
        frozenset(),
        frozenset({POLYGON_ELEMENT, OUTLINE_ELEMENT, MARK_ELEMENT}),
    ),
    POLYGON_ELEMENT: (frozenset({"id"}), frozenset({RING_ELEMENT})),
    RING_ELEMENT: (frozenset({"points"}), frozenset()),
    OUTLINE_ELEMENT: (frozenset({"points"}), frozenset()),
    MARK_ELEMENT: (frozenset(_MARK_ATTRIBUTES), frozenset()),
    READOUT_ELEMENT: (
        frozenset({*_READOUT_ATTRIBUTES, "targets"}),
        frozenset({SCALE_ELEMENT, CONVERSION_ELEMENT}),
    ),
    SCALE_ELEMENT: (frozenset(_SCALE_ATTRIBUTES), frozenset({STOP_ELEMENT})),
    STOP_ELEMENT: (frozenset({"position", "color"}), frozenset()),
    FIGURE_ELEMENT: (frozenset(_FIGURE_ATTRIBUTES), frozenset({KNOB_ELEMENT})),
    POPULATION_ELEMENT: (
        frozenset(_POPULATION_ATTRIBUTES),
        frozenset(
            {
                KNOB_ELEMENT,
                SIMULATION_ELEMENT,
                SAMPLE_ELEMENT,
                SCAN_ELEMENT,
                SCALAR_ELEMENT,
                BOX_PLOT_ELEMENT,
                HISTOGRAM_ELEMENT,
            }
        ),
    ),
    SAMPLE_ELEMENT: (
        frozenset({"n", "seed"}),
        frozenset({*_DISTRIBUTIONS, MEASURED_ELEMENT, TARGET_ELEMENT}),
    ),
    NORMAL_ELEMENT: (frozenset({"name", "mean", "sd"}), frozenset()),
    LOGNORMAL_ELEMENT: (frozenset({"name", "s", "scale"}), frozenset()),
    MULTIVARIATE_ELEMENT: (
        frozenset({"names", "knob", "edges"}),
        frozenset({TABLE_ELEMENT}),
    ),
    TABLE_ELEMENT: (frozenset({"mean", "covariance"}), frozenset()),
    MEASURED_ELEMENT: (frozenset({"name", "value", "cv"}), frozenset()),
    TARGET_ELEMENT: (frozenset({"target", "formula"}), frozenset()),
    SCAN_ELEMENT: (frozenset({"knob", "values"}), frozenset()),
    SCALAR_ELEMENT: (frozenset(_SCALAR_ATTRIBUTES), frozenset()),
    BOX_PLOT_ELEMENT: (frozenset(_BOX_PLOT_ATTRIBUTES), frozenset()),
    HISTOGRAM_ELEMENT: (frozenset(_HISTOGRAM_ATTRIBUTES), frozenset()),
}

#: what the annotation declares: a panel, a map panel or a live figure
type _Declared = Panel | MapPanel | ExperimentFigure | PopulationPanel

#: a panel or one of its parts, which the writer reads the fields of
type _Part = (
    Panel
    | PanelSimulation
    | PanelUncertainty
    | PanelSteadyState
    | Knob
    | Choice
    | PanelCurve
    | PanelData
    | PanelBand
    | MapPanel
    | MapReadout
    | MapMark
    | ColorScaleSpec
    | ExperimentFigure
    | PopulationPanel
    | PanelScalar
    | ScalarBoxPlot
    | DrawHistogram
)


@dataclass(frozen=True)
class PanelProblem:
    """A panel of the annotation of a model which cannot be read.

    Attributes:
        panel_id: the id of the panel, empty for an element without one.
        reason: why the panel cannot be read, the message of the error.
    """

    panel_id: str
    reason: str


@dataclass(frozen=True)
class ModelPanels:
    """The panels of the annotation of a model and the entities they may set.

    Attributes:
        panels: the panels by their id, in the order of the annotation.
        problems: the panels, map panels and live figures which cannot be
            read, see `panels_from_sbml`.
        maps: the map panels by their id, in the order of the annotation.
        figures: the live figures the model declares by their id, in the order
            of the annotation, see `sbmlsim.panel.ExperimentFigure`.
        populations: the population panels by their id, in the order of the
            annotation, see `sbmlsim.panel.PopulationPanel`.
        entities: the ids a pre-initialization of the model can set, the
            target of a knob, of a derived target or of `preinit`: its
            parameters, species, compartments and species references of an
            id, and `[S]`, the concentration, of every species `S`; `None`
            for a hierarchical model, whose entities are the ones of its
            flattened model, which libsbml does not read without flattening
            it.
        ruled: the entities whose value a rule of the model gives at every
            time, by their id to the kind of the rule, see `rule_variables`;
            `None` for a hierarchical model, as `entities`.
    """

    panels: dict[str, Panel]
    problems: tuple[PanelProblem, ...]
    entities: frozenset[str] | None
    ruled: Mapping[str, str] | None = None
    maps: dict[str, MapPanel] = field(default_factory=dict)
    figures: dict[str, ExperimentFigure] = field(default_factory=dict)
    populations: dict[str, PopulationPanel] = field(default_factory=dict)


# ----------------------------------------------------------------------------
# reading
# ----------------------------------------------------------------------------
def panels_from_sbml(
    sbml: Path | str,
) -> tuple[dict[str, Panel], tuple[PanelProblem, ...]]:
    """Read the panels of the annotation of the model of an SBML.

    Args:
        sbml: the path of the SBML file or the SBML itself, i.e. a string
            which starts with `<`.

    Returns:
        The panels by their id, in the order of the annotation, and the
        problems: a panel which is not valid, one of another contract version
        and one of an id which another panel of the model has as well, which
        keeps the first of them. A model without the annotation has neither.

    Raises:
        FileNotFoundError: for a path which is no file.
        ValueError: for a source which is no SBML model; a panel which cannot
            be read is a problem and no error.
    """
    read = read_panels(sbml)
    return read.panels, read.problems


def read_panels(sbml: Path | str) -> ModelPanels:
    """Read the panels of the annotation of a model and the entities of the model.

    It reads the SBML once for both, which is what a project keeps per variant
    (`sbmlsim.project.Project.panels_of`, `Project.model_entities`), so the
    service checks the targets of the panels against the model when it starts
    without reading or loading it again.

    Args:
        sbml: the path of the SBML file or the SBML itself, i.e. a string
            which starts with `<`.

    Returns:
        The panels, their problems and the entities, see `ModelPanels`.

    Raises:
        FileNotFoundError: for a path which is no file.
        ValueError: for a source which is no SBML model; a panel which cannot
            be read is a problem and no error.
    """
    model: libsbml.Model = _document_of(sbml).getModel()
    panels: dict[str, Panel] = {}
    maps: dict[str, MapPanel] = {}
    figures: dict[str, ExperimentFigure] = {}
    populations: dict[str, PopulationPanel] = {}
    problems: list[PanelProblem] = []
    problems.extend(_old_annotation_problems(model))
    for element in _part_elements(model):
        part_id: str = element.getAttrValue("id")
        try:
            if element.getName() not in PART_ELEMENTS:
                raise ValueError(
                    f"The annotation {PANEL_NS} declares the element "
                    f"'{element.getName()}', which is no '{PANEL_ELEMENT}', "
                    f"'{MAP_ELEMENT}', '{FIGURE_ELEMENT}' or "
                    f"'{POPULATION_ELEMENT}'."
                )
            _check_element(element, f"the {element.getName()} '{part_id}'")
            part = _read_part(element)
        except (TypeError, ValueError) as error:
            problems.append(PanelProblem(part_id, str(error)))
            continue
        if (
            part.id in panels
            or part.id in maps
            or part.id in figures
            or part.id in populations
        ):
            problems.append(
                PanelProblem(
                    part.id,
                    f"The model declares the panel '{part.id}' twice; the first "
                    "one is read.",
                )
            )
            continue
        if isinstance(part, MapPanel):
            maps[part.id] = part
        elif isinstance(part, ExperimentFigure):
            figures[part.id] = part
        elif isinstance(part, PopulationPanel):
            populations[part.id] = part
        else:
            panels[part.id] = part
    entities = _entities_of(model)
    return ModelPanels(
        panels=panels,
        problems=tuple(problems),
        entities=entities,
        ruled=None if entities is None else rule_variables(model),
        maps=maps,
        figures=figures,
        populations=populations,
    )


def _check_element(element: libsbml.XMLNode, where: str) -> None:
    """Check an element of the annotation and its children against `_SCHEMA`.

    An attribute without a namespace or in `PANEL_NS` and a child in
    `PANEL_NS` belong to the annotation; an attribute or a child of another
    namespace is left to its own reader.

    Args:
        element: the element, whose name is a key of `_SCHEMA`.
        where: the element in a message, e.g. `the panel 'renal'`.

    Raises:
        ValueError: naming the element and the part, for an attribute or a
            child the annotation does not have, e.g. `timeshift`.
    """
    name = element.getName()
    attributes, children = _SCHEMA[name]
    if name == SAMPLE_ELEMENT:
        for k in range(element.getNumChildren()):
            child = element.getChild(k)
            if (
                child.isElement()
                and child.getURI() in ("", PANEL_NS)
                and child.getName() not in children
            ):
                raise ValueError(
                    f"The distribution '{child.getName()}' of {where} has no "
                    "closed-form transform of standard normals; the supported "
                    f"distributions are {', '.join(_DISTRIBUTIONS)}."
                )
    for k in range(element.getAttributesLength()):
        attribute: str = element.getAttrName(k)
        uri: str = element.getAttrURI(k)
        if uri not in ("", PANEL_NS):
            continue
        if attribute not in attributes:
            raise ValueError(
                f"The element '{name}' of {where} has the attribute '{attribute}', "
                f"which the annotation {PANEL_NS} does not have; it has "
                f"{sorted(attributes)}."
            )
    for k in range(element.getNumChildren()):
        child: libsbml.XMLNode = element.getChild(k)
        if not child.isElement() or child.getURI() not in ("", PANEL_NS):
            continue
        if child.getName() not in children:
            raise ValueError(
                f"The element '{name}' of {where} has the child "
                f"'{child.getName()}', which the annotation {PANEL_NS} does not "
                f"have; it has {sorted(children)}."
            )
        _check_element(child, where)


def _old_annotation_problems(model: libsbml.Model) -> list[PanelProblem]:
    """Get the problems of an annotation of an earlier sbmlsim, see `OLD_PANEL_NS`.

    Args:
        model: the model.

    Returns:
        A problem for every part an annotation of an earlier namespace declares,
        which says to write the annotation again, none for a model without one.
    """
    if not model.isSetAnnotation():
        return []
    annotation: libsbml.XMLNode = model.getAnnotation()
    problems: list[PanelProblem] = []
    for k in range(annotation.getNumChildren()):
        child: libsbml.XMLNode = annotation.getChild(k)
        if child.getName() != PANELS_ELEMENT or child.getURI() not in OLD_PANEL_NS:
            continue
        for j in range(child.getNumChildren()):
            part: libsbml.XMLNode = child.getChild(j)
            if not part.isElement():
                continue
            part_id: str = part.getAttrValue("id")
            problems.append(
                PanelProblem(
                    part_id,
                    f"The {part.getName()} '{part_id}' is declared in the annotation "
                    f"{child.getURI()} of an earlier sbmlsim, whose elements mean "
                    f"other simulations than the ones of {PANEL_NS}; run the "
                    f"factory of the model again, which writes the annotation of "
                    f"{PANEL_NS}.",
                )
            )
    return problems


def _read_part(
    element: libsbml.XMLNode,
) -> Panel | MapPanel | ExperimentFigure | PopulationPanel:
    """Read a `panel`, `map`, `figure` or `population` element of the annotation.

    Raises:
        TypeError, ValueError: for an element which declares no valid part;
            `read_panels` reports either as a problem.
    """
    name = element.getName()
    if name == MAP_ELEMENT:
        return map_from_payload(_map_payload(element))
    if name == POPULATION_ELEMENT:
        return population_from_payload(_population_payload(element))
    if name == FIGURE_ELEMENT:
        payload = _fields_of(element, _FIGURE_ATTRIBUTES)
        payload["knobs"] = [
            _knob_payload(knob) for knob in _children(element, KNOB_ELEMENT)
        ]
        return ExperimentFigure.model_validate(payload)
    return panel_from_payload(_panel_payload(element))


def _entities_of(model: libsbml.Model) -> frozenset[str] | None:
    """Get the ids a pre-initialization of a model can set, see `ModelPanels`.

    Args:
        model: the model.

    Returns:
        The ids, `None` for a model with submodels.
    """
    comp: libsbml.CompModelPlugin | None = model.getPlugin("comp")
    if comp is not None and comp.getNumSubmodels() > 0:
        return None
    species = [model.getSpecies(k).getId() for k in range(model.getNumSpecies())]
    ids = {
        *species,
        *(f"[{one}]" for one in species),
        *(model.getParameter(k).getId() for k in range(model.getNumParameters())),
        *(model.getCompartment(k).getId() for k in range(model.getNumCompartments())),
    }
    for k in range(model.getNumReactions()):
        reaction: libsbml.Reaction = model.getReaction(k)
        references = [
            *(reaction.getReactant(j) for j in range(reaction.getNumReactants())),
            *(reaction.getProduct(j) for j in range(reaction.getNumProducts())),
        ]
        ids.update(one.getId() for one in references if one.isSetId())
    return frozenset(ids)


#: the kind of an assignment rule, see `rule_variables`
ASSIGNMENT_RULE: Final = "assignment rule"
#: the kind of an algebraic rule, see `rule_variables`
ALGEBRAIC_RULE: Final = "algebraic rule"


def rule_variables(model: libsbml.Model) -> dict[str, str]:
    """Get the entities of a model whose value a rule gives at every time.

    An initial value of such an entity, a value of the pre-initialization or
    an initial assignment, is not its value, so it is no derived target of a
    panel (`sbmlsim.panel.PanelSimulation.derived`), which the service sets
    before the initialization and the bundle of the panels as an initial
    assignment (`sbmlsim.serve.export`): the variable of an assignment rule,
    and an entity an algebraic rule determines, which is every entity of no
    constant value its math reads and nothing else determines (no assignment
    or rate rule, and no reaction for a species which is no boundary
    species). The variable of a rate rule is none of them: its initial value
    is the start of its integration, which an initial assignment sets.

    Args:
        model: the model, which has no submodels.

    Returns:
        The kind of the rule, `ASSIGNMENT_RULE` or `ALGEBRAIC_RULE`, by the id
        of every such entity.
    """
    ruled: dict[str, str] = {}
    rated: set[str] = set()
    algebraic: list[libsbml.Rule] = []
    for k in range(model.getNumRules()):
        rule: libsbml.Rule = model.getRule(k)
        if rule.isAlgebraic():
            algebraic.append(rule)
        elif rule.isAssignment():
            ruled[rule.getVariable()] = ASSIGNMENT_RULE
        else:
            rated.add(rule.getVariable())
    if not algebraic:
        return ruled
    reacting: set[str] = set()
    for k in range(model.getNumReactions()):
        reaction: libsbml.Reaction = model.getReaction(k)
        for j in range(reaction.getNumReactants()):
            reacting.add(reaction.getReactant(j).getSpecies())
        for j in range(reaction.getNumProducts()):
            reacting.add(reaction.getProduct(j).getSpecies())
    for rule in algebraic:
        for name in _names_of(rule.getMath()):
            element = model.getElementBySId(name)
            if name in ruled or name in rated:
                continue
            # whether its value is constant or given by a reaction
            if isinstance(element, libsbml.Species):
                otherwise = element.getConstant() or (
                    name in reacting and not element.getBoundaryCondition()
                )
            elif isinstance(
                element,
                (libsbml.Parameter, libsbml.Compartment, libsbml.SpeciesReference),
            ):
                otherwise = element.getConstant()
            else:
                # a reaction, its rate, or an id which is no entity
                otherwise = True
            if not otherwise:
                ruled[name] = ALGEBRAIC_RULE
    return ruled


def _names_of(node: libsbml.ASTNode | None) -> Iterator[str]:
    """Get the identifiers a math reads, each where it is read.

    Args:
        node: the math, `None` for a rule without one.

    Yields:
        The name of every node of an identifier, which is no csymbol.
    """
    if node is None:
        return
    if node.getType() == libsbml.AST_NAME:
        yield node.getName()
    for k in range(node.getNumChildren()):
        yield from _names_of(node.getChild(k))


def _document_of(sbml: Path | str) -> libsbml.SBMLDocument:
    """Read the document of an SBML file or of the SBML itself.

    Args:
        sbml: the path of the SBML file or the SBML itself.

    Returns:
        The document, which has a model.

    Raises:
        FileNotFoundError: for a path which is no file.
        ValueError: for a source which is no SBML model.
    """
    content = sbml if isinstance(sbml, str) and sbml.lstrip().startswith("<") else None
    if content is None and not Path(sbml).is_file():
        raise FileNotFoundError(f"The SBML file '{sbml}' does not exist.")
    document: libsbml.SBMLDocument = (
        libsbml.readSBMLFromString(content)
        if content is not None
        else libsbml.readSBMLFromFile(str(sbml))
    )
    if document.getModel() is None:
        where = "The SBML" if content is not None else f"'{sbml}'"
        raise ValueError(f"{where} is no SBML model, it has no panels.")
    return document


def _panels_index(model: libsbml.Model) -> int:
    """Get the index of the `panels` element in the annotation, `-1` for none."""
    if not model.isSetAnnotation():
        return -1
    annotation: libsbml.XMLNode = model.getAnnotation()
    for k in range(annotation.getNumChildren()):
        child: libsbml.XMLNode = annotation.getChild(k)
        if child.getName() == PANELS_ELEMENT and child.getURI() == PANEL_NS:
            return k
    return -1


def _part_elements(model: libsbml.Model) -> Iterator[libsbml.XMLNode]:
    """Iterate the elements of the `panels` element of the annotation, in their order.

    Yields:
        The elements of its namespace, the `panel`, `map` and `figure`
        elements and any other, which `read_panels` reports as a problem;
        none for a model without the annotation.
    """
    k = _panels_index(model)
    if k < 0:
        return
    parent: libsbml.XMLNode = model.getAnnotation().getChild(k)
    for j in range(parent.getNumChildren()):
        child: libsbml.XMLNode = parent.getChild(j)
        if child.isElement() and child.getURI() in ("", PANEL_NS):
            yield child


def _children(element: libsbml.XMLNode, name: str) -> Iterator[libsbml.XMLNode]:
    """Iterate the children of an element which have a name, in their order.

    Yields:
        The children; the text between two elements has no name and is left
        out.
    """
    for k in range(element.getNumChildren()):
        child: libsbml.XMLNode = element.getChild(k)
        if child.getName() == name:
            yield child


def _fields_of(element: libsbml.XMLNode, names: Mapping[str, str]) -> dict[str, Any]:
    """Get the fields an element declares, by the name of the field.

    Args:
        element: the element.
        names: the field of every attribute, by the attribute.

    Returns:
        The text of every attribute which is set, by its field; an attribute
        which is not set is left out, so the field keeps its default.
    """
    return {
        field: element.getAttrValue(attribute)
        for attribute, field in names.items()
        if element.hasAttr(attribute)
    }


def _panel_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the `panel/2` payload of a `panel` element, `panel_from_payload` reads it."""
    return {
        "contract": CONTRACT,
        "panel": _fields_of(element, _PANEL_ATTRIBUTES),
        "axes": [_knob_payload(knob) for knob in _children(element, KNOB_ELEMENT)],
        "curves": [
            _curve_payload(curve) for curve in _children(element, CURVE_ELEMENT)
        ],
        "data": [_data_payload(data) for data in _children(element, DATA_ELEMENT)],
        "bands": [
            _fields_of(band, _BAND_ATTRIBUTES)
            for band in _children(element, BAND_ELEMENT)
        ],
        "simulation": _simulation_payload(element),
    }


def _curve_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the payload of a `curve` or a `zoneCurve` element, of its conversion."""
    payload = _fields_of(element, _CURVE_ATTRIBUTES)
    conversion = _conversion_payload(element)
    if conversion is not None:
        payload["conversion"] = conversion
    return payload


def _conversion_payload(element: libsbml.XMLNode) -> dict[str, Any] | None:
    """Get the payload of the `conversion` child of an element, `None` without."""
    conversions = list(_children(element, CONVERSION_ELEMENT))
    if not conversions:
        return None
    if len(conversions) > 1:
        raise ValueError(
            f"The '{element.getName()}' '{element.getAttrValue('id')}' has "
            f"{len(conversions)} '{CONVERSION_ELEMENT}' children; it converts its "
            f"values by one."
        )
    return _fields_of(conversions[0], _CONVERSION_ATTRIBUTES)


def _at_payload(element: libsbml.XMLNode, what: str) -> dict[str, str]:
    """Get the state of the `at` children of an element, by the id of the knob.

    Args:
        element: the element, of a series or of a change.
        what: the element, which a problem names, e.g. `the series 'x'`.

    Raises:
        ValueError: naming the element, for an `at` child without a `knob`.
    """
    at: dict[str, str] = {}
    for condition in _children(element, AT_ELEMENT):
        knob = condition.getAttrValue("knob")
        if not knob:
            raise ValueError(
                f"An '{AT_ELEMENT}' of {what} has no 'knob': a state is the value "
                f"a knob of the panel takes."
            )
        at[knob] = condition.getAttrValue("value")
    return at


def _select_value(select: libsbml.XMLNode, series: str, column: str) -> str | None:
    """Get the value a `select` element selects, `None` for a missing value.

    Args:
        select: the `select` element.
        series: the id of the series, for the error.
        column: the column of the element, for the error.

    Returns:
        The text of its `value`, or `None` for `missing="true"`, the rows whose
        column has no value.

    Raises:
        ValueError: naming the series and the column, for a `missing` which is
            not `true` and for an element of `missing` and a `value`.
    """
    if not select.hasAttr(SELECT_MISSING):
        return select.getAttrValue("value")
    missing = select.getAttrValue(SELECT_MISSING)
    if missing != "true" or select.hasAttr("value"):
        raise ValueError(
            f"The '{SELECT_ELEMENT}' of the column '{column}' of the series "
            f"'{series}' has {SELECT_MISSING}={missing!r}"
            f"{' and a value' if select.hasAttr('value') else ''}: a row is "
            f"selected by a 'value' or by {SELECT_MISSING}=\"true\", the rows "
            f"whose column has no value."
        )
    return None


def _data_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the payload of a `data` element, its `select` and `at` children.

    Args:
        element: the `data` element.

    Returns:
        The fields of the element with its `select` children as its `sel` and
        its `at` children as its `at`.

    Raises:
        ValueError: naming the series, for a `select` child without a
            `column`, which selects no rows, and for an `at` child without a
            `knob`, which is the state of no knob; `panels_from_sbml` reports
            either as a problem of its panel.
    """
    payload = _fields_of(element, _DATA_ATTRIBUTES)
    sel: dict[str, str | None] = {}
    for select in _children(element, SELECT_ELEMENT):
        column = select.getAttrValue("column")
        if not column:
            raise ValueError(
                f"A '{SELECT_ELEMENT}' of the series "
                f"'{element.getAttrValue('id')}' has no 'column': the rows of a "
                f"series are selected by the value of a column of its dataset."
            )
        sel[column] = _select_value(select, element.getAttrValue("id"), column)
    if sel:
        payload["sel"] = sel
    at = _at_payload(element, f"the series '{element.getAttrValue('id')}'")
    if at:
        payload["at"] = at
    return payload


def _knob_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the payload of a `knob` element, its `option` children its choices."""
    payload = _fields_of(element, _KNOB_READ)
    choices = [
        _fields_of(option, _CHOICE_ATTRIBUTES)
        for option in _children(element, OPTION_ELEMENT)
    ]
    if choices:
        payload["choices"] = choices
    return payload


def _simulation_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the payload of the `simulation` of a `panel` element.

    Args:
        element: the `panel` element.

    Returns:
        The fields of its first `simulation` element with its `preinit`,
        its `derived` and its `dosing` children, empty for a panel without
        one, which is no panel.
    """
    simulations = list(_children(element, SIMULATION_ELEMENT))
    if not simulations:
        return {}
    payload = _fields_of(simulations[0], _SIMULATION_ATTRIBUTES)
    if simulations[0].hasAttr("times"):
        payload["times"] = simulations[0].getAttrValue("times").split()
    preinit = {
        value.getAttrValue("target"): value.getAttrValue("value")
        for value in _children(simulations[0], PREINIT_ELEMENT)
    }
    if preinit:
        payload["preinit"] = preinit
    derived = {
        value.getAttrValue("target"): value.getAttrValue("formula")
        for value in _children(simulations[0], DERIVED_ELEMENT)
    }
    if derived:
        payload["derived"] = derived
    dosing = [
        {
            field: value.getAttrValue(field)
            for field in ("target", "dose", "interval", "duration")
            if value.hasAttr(field)
        }
        for value in _children(simulations[0], DOSING_ELEMENT)
    ]
    if dosing:
        payload["dosing"] = dosing
    uncertainty = list(_children(simulations[0], UNCERTAINTY_ELEMENT))
    if uncertainty:
        payload["uncertainty"] = _fields_of(uncertainty[0], _UNCERTAINTY_ATTRIBUTES)
    steady_state = list(_children(simulations[0], STEADY_STATE_ELEMENT))
    if steady_state:
        payload["steady_state"] = _fields_of(steady_state[0], _STEADY_STATE_ATTRIBUTES)
    changes = []
    for value in _children(simulations[0], CHANGE_ELEMENT):
        change = _fields_of(value, _CHANGE_ATTRIBUTES)
        at = _at_payload(
            value,
            f"the change of '{value.getAttrValue('target')}' at "
            f"{value.getAttrValue('time')}",
        )
        if at:
            change["at"] = at
        changes.append(change)
    if changes:
        payload["changes"] = changes
    return payload


def _points_of(text: str) -> list[list[str]]:
    """Get the points of the `points` of a ring, `x,y` pairs separated by spaces.

    Raises:
        ValueError: for a pair which is no `x,y`.
    """
    points = []
    for pair in text.split():
        numbers = pair.split(",")
        if len(numbers) != 2:
            raise ValueError(f"The point '{pair}' of a ring is no 'x,y'.")
        points.append(numbers)
    return points


def _map_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the `mappanel/1` payload of a `map` element, `map_from_payload` reads it."""
    geometry: dict[str, Any] = {"rings": [], "ids": [], "outline": [], "marks": []}
    for node in _children(element, GEOMETRY_ELEMENT):
        for polygon in _children(node, POLYGON_ELEMENT):
            geometry["ids"].append(polygon.getAttrValue("id"))
            geometry["rings"].append(
                [
                    _points_of(ring.getAttrValue("points"))
                    for ring in _children(polygon, RING_ELEMENT)
                ]
            )
        geometry["outline"] = [
            _points_of(ring.getAttrValue("points"))
            for ring in _children(node, OUTLINE_ELEMENT)
        ]
        geometry["marks"] = [
            _fields_of(mark, _MARK_ATTRIBUTES) for mark in _children(node, MARK_ELEMENT)
        ]
    readouts = []
    for node in _children(element, READOUT_ELEMENT):
        readout = _fields_of(node, _READOUT_ATTRIBUTES)
        readout["targets"] = node.getAttrValue("targets").split()
        scales = list(_children(node, SCALE_ELEMENT))
        if scales:
            scale = _fields_of(scales[0], _SCALE_ATTRIBUTES)
            stops = [
                [stop.getAttrValue("position"), stop.getAttrValue("color")]
                for stop in _children(scales[0], STOP_ELEMENT)
            ]
            if stops:
                scale["stops"] = stops
            readout["scale"] = scale
        conversion = _conversion_payload(node)
        if conversion is not None:
            readout["conversion"] = conversion
        readouts.append(readout)
    return {
        "contract": MAP_CONTRACT,
        "map": _fields_of(element, _MAP_ATTRIBUTES),
        "geometry": geometry,
        "readouts": readouts,
        "axes": [_knob_payload(knob) for knob in _children(element, KNOB_ELEMENT)],
        "simulation": _simulation_payload(element),
        "curves_of_zone": [
            _curve_payload(curve) for curve in _children(element, ZONE_CURVE_ELEMENT)
        ],
    }


def _numbers_of(element: libsbml.XMLNode, attribute: str) -> list[str]:
    """Get the numbers of an attribute of numbers separated by spaces."""
    return element.getAttrValue(attribute).split()


def _parameter_of(text: str) -> float | str:
    """Get a parameter of a distribution, a number or else the formula."""
    try:
        return float(text)
    except ValueError:
        return text


def _draw_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the payload of a `normal`, `lognormal` or `multivariateNormal` element."""
    name = element.getName()
    if name == NORMAL_ELEMENT:
        return {
            "kind": "normal",
            "name": element.getAttrValue("name"),
            "mean": _parameter_of(element.getAttrValue("mean")),
            "sd": _parameter_of(element.getAttrValue("sd")),
        }
    if name == LOGNORMAL_ELEMENT:
        return {
            "kind": "lognormal",
            "name": element.getAttrValue("name"),
            "s": _parameter_of(element.getAttrValue("s")),
            "scale": _parameter_of(element.getAttrValue("scale")),
        }
    names = element.getAttrValue("names").split()
    tables = []
    for table in _children(element, TABLE_ELEMENT):
        mean = _numbers_of(table, "mean")
        numbers = _numbers_of(table, "covariance")
        n = len(mean)
        if len(numbers) != n * n:
            raise ValueError(
                f"The covariance of a table of {names} has {len(numbers)} numbers "
                f"and not {n} * {n}."
            )
        tables.append(
            {
                "mean": mean,
                "covariance": [numbers[i * n : (i + 1) * n] for i in range(n)],
            }
        )
    payload: dict[str, Any] = {"kind": "multivariate_normal", "names": names}
    if element.hasAttr("knob"):
        payload["by"] = {
            "knob": element.getAttrValue("knob"),
            "edges": _numbers_of(element, "edges"),
            "tables": tables,
        }
    elif len(tables) == 1:
        payload["table"] = tables[0]
    else:
        raise ValueError(
            f"The multivariate normal of {names} has no 'knob' and {len(tables)} "
            "tables; it needs one table or a knob."
        )
    return payload


def _population_payload(element: libsbml.XMLNode) -> dict[str, Any]:
    """Get the `populationpanel/1` payload of a `population` element."""
    samples = list(_children(element, SAMPLE_ELEMENT))
    scans = list(_children(element, SCAN_ELEMENT))
    for found, name in ((samples, SAMPLE_ELEMENT), (scans, SCAN_ELEMENT)):
        if len(found) > 1:
            raise ValueError(
                f"The population '{element.getAttrValue('id')}' declares "
                f"{len(found)} '{name}' elements; it has one."
            )
    population: dict[str, Any] = {}
    if samples:
        sample = samples[0]
        population = {
            **_fields_of(sample, {"n": "n", "seed": "seed"}),
            "draws": [
                _draw_payload(child)
                for k in range(sample.getNumChildren())
                if (child := sample.getChild(k)).getName() in _DISTRIBUTIONS
            ],
            "measured": [
                _fields_of(m, {"name": "name", "value": "value", "cv": "cv"})
                for m in _children(sample, MEASURED_ELEMENT)
            ],
            "targets": {
                t.getAttrValue("target"): t.getAttrValue("formula")
                for t in _children(sample, TARGET_ELEMENT)
            },
        }
    scan = (
        {
            "knob": scans[0].getAttrValue("knob"),
            "values": _numbers_of(scans[0], "values"),
        }
        if scans
        else {}
    )
    plots = []
    for k in range(element.getNumChildren()):
        child = element.getChild(k)
        if child.getName() == BOX_PLOT_ELEMENT:
            plots.append({"kind": "box", **_fields_of(child, _BOX_PLOT_ATTRIBUTES)})
        elif child.getName() == HISTOGRAM_ELEMENT:
            plots.append(
                {"kind": "histogram", **_fields_of(child, _HISTOGRAM_ATTRIBUTES)}
            )
    return {
        "contract": POPULATION_CONTRACT,
        "panel": _fields_of(element, _POPULATION_ATTRIBUTES),
        "axes": [_knob_payload(knob) for knob in _children(element, KNOB_ELEMENT)],
        "simulation": _simulation_payload(element),
        "population": population,
        "scan": scan,
        "scalars": [
            _fields_of(scalar, _SCALAR_ATTRIBUTES)
            for scalar in _children(element, SCALAR_ELEMENT)
        ],
        "plots": plots,
    }


# ----------------------------------------------------------------------------
# writing
# ----------------------------------------------------------------------------
def panels_to_annotation(panels: Sequence[_Declared]) -> str:
    """Get the XML of the annotation of the panels of a model.

    Args:
        panels: the panels, in the order they are written.

    Returns:
        The `annotation` element with the `panels` element of the namespace
        `PANEL_NS`, which `panels_from_sbml` reads back.

    Raises:
        ValueError: naming the ids, if two panels have one id.
    """
    return f"<annotation>{_panels_xml(panels)}</annotation>"


def write_panels(sbml_in: Path, sbml_out: Path, panels: Sequence[_Declared]) -> None:
    """Write an SBML with the annotation of the panels of its model.

    The `panels` element of an annotation the model carries is replaced and
    its other annotations, e.g. its RDF metadata, stay; no panel removes the
    element. Nothing of the model itself is changed, so it simulates as it
    did.

    Args:
        sbml_in: the SBML file which is read.
        sbml_out: the SBML file which is written.
        panels: the panels of the model, in the order they are written.

    The annotation is read back before the SBML is written and compared with
    the panels, so a panel which would not read back as itself, e.g. one built
    without its validation (`model_copy`, `model_construct`), is refused here
    and never written into a model it would silently drop out of.

    Raises:
        FileNotFoundError: if the SBML which is read is no file.
        ValueError: for a source which is no SBML model, naming the ids for
            two panels of one id, if the annotation cannot be written into
            the model and, naming the panels, for
            panels which do not read back as themselves; nothing is written
            then.
        OSError: if the SBML cannot be written.
    """
    document: libsbml.SBMLDocument = _document_of(sbml_in)
    model: libsbml.Model = document.getModel()
    _remove_panels(model)
    if panels:
        _add_panels(model, panels)
        _check_read_back(model, panels)
    if libsbml.writeSBMLToFile(document, str(sbml_out)) != 1:
        raise OSError(f"The SBML with the panels cannot be written into '{sbml_out}'.")
    logger.info(
        "The annotation of %d panels was written into '%s'", len(panels), sbml_out
    )


def _check_read_back(model: libsbml.Model, panels: Sequence[_Declared]) -> None:
    """Check that the annotation of a model reads back as the panels it was written of.

    Args:
        model: the model with the annotation of the panels.
        panels: the panels, in the order they were written.

    Raises:
        ValueError: naming the panels and why, for every panel which does not
            read back as itself.
    """
    elements = list(_part_elements(model))
    lost: list[str] = []
    for k, panel in enumerate(panels):
        if k >= len(elements):
            lost.append(f"'{panel.id}': not written")
            continue
        try:
            back = _read_part(elements[k])
        except (TypeError, ValueError) as error:
            lost.append(f"'{panel.id}': {error}")
            continue
        if back != panel:
            lost.append(f"'{panel.id}': it reads back as another declaration")
    if lost:
        raise ValueError(
            "The panels do not read back from the annotation as they were "
            "declared, so they are not written: " + "; ".join(lost)
        )


def _remove_panels(model: libsbml.Model) -> None:
    """Remove the `panels` elements from the annotation of a model, if it has one.

    The element of `PANEL_NS` and the ones of `OLD_PANEL_NS`, which an
    annotation written again replaces, so a factory which runs again leaves no
    annotation of an earlier sbmlsim behind.
    """
    if not model.isSetAnnotation():
        return
    annotation: libsbml.XMLNode = model.getAnnotation()
    for k in reversed(range(annotation.getNumChildren())):
        child: libsbml.XMLNode = annotation.getChild(k)
        if child.getName() == PANELS_ELEMENT and child.getURI() in (
            PANEL_NS,
            *OLD_PANEL_NS,
        ):
            annotation.removeChild(k)
    if annotation.getNumChildren() == 0:
        model.unsetAnnotation()


def _add_panels(model: libsbml.Model, panels: Sequence[_Declared]) -> None:
    """Add the `panels` element to the annotation of a model.

    The element is added to the annotation in place, as the record of a
    derivation is (`sbmlsim.model.provenance`): libsbml checks an annotation
    it is given as a whole against the `metaid` of the model, which a model of
    the wild does not always have.

    Args:
        model: the model, without a `panels` element.
        panels: the panels, in the order they are written.

    Raises:
        ValueError: if the annotation cannot be written into the model.
    """
    xml = (
        _panels_xml(panels) if model.isSetAnnotation() else panels_to_annotation(panels)
    )
    node: libsbml.XMLNode | None = libsbml.XMLNode.convertStringToXMLNode(xml)
    if node is None:
        raise ValueError(f"The annotation of the panels is no XML: {xml}")
    success: int = (
        model.getAnnotation().addChild(node)
        if model.isSetAnnotation()
        else model.setAnnotation(node)
    )
    if success != libsbml.LIBSBML_OPERATION_SUCCESS:
        raise ValueError(
            f"The annotation of {len(panels)} panels cannot be written into the "
            f"model '{model.getId()}': "
            f"{libsbml.OperationReturnValue_toString(success)}"
        )


def _panels_xml(panels: Sequence[_Declared]) -> str:
    """Get the XML of the `panels` element of the panels.

    Raises:
        ValueError: naming the ids, if two panels have one id: a reader keeps
            the first panel of an id and reports the others
            (`panels_from_sbml`), so the annotation would not read back as the
            panels it was written of.
    """
    ids = [panel.id for panel in panels]
    repeated = sorted({one for one in ids if ids.count(one) > 1})
    if repeated:
        raise ValueError(
            f"The panels repeat the ids {repeated}; an id names one panel."
        )
    elements = "".join(_part_xml(panel) for panel in panels)
    return f'<{PANELS_ELEMENT} xmlns="{PANEL_NS}">{elements}</{PANELS_ELEMENT}>'


def _part_xml(part: _Declared) -> str:
    """Get the XML of the element of a panel, a map panel or a live figure."""
    if isinstance(part, MapPanel):
        return _map_xml(part)
    if isinstance(part, PopulationPanel):
        return _population_xml(part)
    if isinstance(part, ExperimentFigure):
        knobs = "".join(_knob_xml(knob) for knob in part.knobs)
        return _element_xml(FIGURE_ELEMENT, part, _FIGURE_ATTRIBUTES, knobs)
    return _panel_xml(part)


def _parameter_xml(value: float | str) -> str:
    """Get a parameter of a distribution, the repr of a number or the formula."""
    return quoteattr(value if isinstance(value, str) else repr(value))


def _numbers_xml(values: Sequence[float]) -> str:
    """Get numbers separated by spaces, every one the repr of its double."""
    return quoteattr(" ".join(repr(float(v)) for v in values))


def _draw_xml(draw: Normal | LogNormal | MultivariateNormal) -> str:
    """Get the XML of a distribution of a population."""
    if isinstance(draw, Normal):
        return (
            f"<{NORMAL_ELEMENT} name={quoteattr(draw.name)} "
            f"mean={_parameter_xml(draw.mean)} sd={_parameter_xml(draw.sd)}/>"
        )
    if isinstance(draw, LogNormal):
        return (
            f"<{LOGNORMAL_ELEMENT} name={quoteattr(draw.name)} "
            f"s={_parameter_xml(draw.s)} scale={_parameter_xml(draw.scale)}/>"
        )
    tables = draw.by.tables if draw.by is not None else (draw.table,)
    children = "".join(
        f"<{TABLE_ELEMENT} mean={_numbers_xml(table.mean)} "
        f"covariance={_numbers_xml([x for row in table.covariance for x in row])}/>"
        for table in tables
        if table is not None
    )
    by = (
        ""
        if draw.by is None
        else f" knob={quoteattr(draw.by.knob)} edges={_numbers_xml(draw.by.edges)}"
    )
    return (
        f"<{MULTIVARIATE_ELEMENT} names={quoteattr(' '.join(draw.names))}{by}>"
        f"{children}</{MULTIVARIATE_ELEMENT}>"
    )


def _population_xml(panel: PopulationPanel) -> str:
    """Get the XML of the `population` element of a population panel and its parts."""
    population: PanelPopulation = panel.population
    sample = "".join(
        (
            *(_draw_xml(draw) for draw in population.draws),
            *(
                f"<{MEASURED_ELEMENT} name={quoteattr(m.name)} "
                f"value={quoteattr(m.value)} cv={quoteattr(repr(m.cv))}/>"
                for m in population.measured
            ),
            *(
                f"<{TARGET_ELEMENT} target={quoteattr(target)} "
                f"formula={quoteattr(formula)}/>"
                for target, formula in population.targets.items()
            ),
        )
    )
    scan: PanelScanAxis = panel.scan
    children = "".join(
        (
            _simulation_xml(panel.simulation),
            *(_knob_xml(knob) for knob in panel.knobs),
            f'<{SAMPLE_ELEMENT} n="{population.n}" seed="{population.seed}">'
            f"{sample}</{SAMPLE_ELEMENT}>",
            f"<{SCAN_ELEMENT} knob={quoteattr(scan.knob)} "
            f"values={_numbers_xml(scan.values)}/>",
            *(
                _element_xml(SCALAR_ELEMENT, scalar, _SCALAR_ATTRIBUTES)
                for scalar in panel.scalars
            ),
            *(
                _element_xml(BOX_PLOT_ELEMENT, plot, _BOX_PLOT_ATTRIBUTES)
                if isinstance(plot, ScalarBoxPlot)
                else _element_xml(HISTOGRAM_ELEMENT, plot, _HISTOGRAM_ATTRIBUTES)
                for plot in panel.plots
            ),
        )
    )
    return _element_xml(POPULATION_ELEMENT, panel, _POPULATION_ATTRIBUTES, children)


def _points_xml(ring: Sequence[tuple[float, float]]) -> str:
    """Get the `points` of a ring, the exact `x,y` pairs separated by spaces."""
    return quoteattr(" ".join(f"{x!r},{y!r}" for x, y in ring))


def _map_xml(panel: MapPanel) -> str:
    """Get the XML of the `map` element of a map panel and of its parts."""
    geometry = panel.geometry
    polygons = "".join(
        f"<{POLYGON_ELEMENT} id={quoteattr(polygon_id)}>"
        + "".join(f"<{RING_ELEMENT} points={_points_xml(ring)}/>" for ring in rings)
        + f"</{POLYGON_ELEMENT}>"
        for polygon_id, rings in zip(geometry.ids, geometry.rings, strict=True)
    )
    outline = "".join(
        f"<{OUTLINE_ELEMENT} points={_points_xml(ring)}/>" for ring in geometry.outline
    )
    marks = "".join(
        _element_xml(MARK_ELEMENT, mark, _MARK_ATTRIBUTES) for mark in geometry.marks
    )
    readouts = "".join(_readout_xml(readout) for readout in panel.readouts)
    children = "".join(
        (
            _simulation_xml(panel.simulation),
            *(_knob_xml(knob) for knob in panel.knobs),
            f"<{GEOMETRY_ELEMENT}>{polygons}{outline}{marks}</{GEOMETRY_ELEMENT}>",
            readouts,
            *(_curve_xml(ZONE_CURVE_ELEMENT, curve) for curve in panel.curves_of_zone),
        )
    )
    return _element_xml(MAP_ELEMENT, panel, _MAP_ATTRIBUTES, children)


def _readout_xml(readout: MapReadout) -> str:
    """Get the XML of a `readout` element, its targets an attribute, its scale a child."""
    scale = ""
    if readout.scale is not None:
        stops = "".join(
            f"<{STOP_ELEMENT} position={quoteattr(repr(position))} "
            f"color={quoteattr(color)}/>"
            for position, color in readout.scale.stops
        )
        scale = _element_xml(SCALE_ELEMENT, readout.scale, _SCALE_ATTRIBUTES, stops)
    # the targets of a readout are selections, which have no white space
    targets = {"targets": " ".join(readout.targets)}
    return _element_xml(
        READOUT_ELEMENT,
        readout,
        _READOUT_ATTRIBUTES,
        scale + _conversion_xml(readout.conversion),
        extra=targets,
    )


def _curve_xml(name: str, curve: PanelCurve) -> str:
    """Get the XML of a `curve` or a `zoneCurve` element, its conversion a child."""
    return _element_xml(
        name, curve, _CURVE_ATTRIBUTES, _conversion_xml(curve.conversion)
    )


def _conversion_xml(conversion: LinearConversion | None) -> str:
    """Get the XML of a `conversion` element, empty for none.

    Its numbers are written as the repr of their doubles, so they read back
    exactly.
    """
    if conversion is None:
        return ""
    unit = "" if conversion.unit is None else f" unit={quoteattr(conversion.unit)}"
    return (
        f"<{CONVERSION_ELEMENT} factor={quoteattr(repr(conversion.factor))} "
        f"offset={quoteattr(repr(conversion.offset))}{unit}/>"
    )


def _panel_xml(panel: Panel) -> str:
    """Get the XML of the `panel` element of a panel and of its parts."""
    children = "".join(
        (
            _simulation_xml(panel.simulation),
            *(_knob_xml(knob) for knob in panel.knobs),
            *(_curve_xml(CURVE_ELEMENT, curve) for curve in panel.curves),
            *(_data_xml(data) for data in panel.data),
            *(
                _element_xml(BAND_ELEMENT, band, _BAND_ATTRIBUTES)
                for band in panel.bands
            ),
        )
    )
    return _element_xml(PANEL_ELEMENT, panel, _PANEL_ATTRIBUTES, children)


def _simulation_xml(simulation: PanelSimulation) -> str:
    """Get the XML of the `simulation` element and its children.

    The `preinit`, the `derived`, the `dosing` and the `uncertainty` of the
    simulation are the children of its element.
    """
    preinit = "".join(
        f"<{PREINIT_ELEMENT} target={quoteattr(target)} value={quoteattr(str(value))}/>"
        for target, value in simulation.preinit.items()
    )
    derived = "".join(
        f"<{DERIVED_ELEMENT} target={quoteattr(target)} formula={quoteattr(formula)}/>"
        for target, formula in simulation.derived.items()
    )
    dosing = "".join(
        f"<{DOSING_ELEMENT} target={quoteattr(item.target)} "
        f"dose={quoteattr(item.dose)} interval={quoteattr(item.interval)}"
        + ("" if item.duration is None else f" duration={quoteattr(item.duration)}")
        + "/>"
        for item in simulation.dosing
    )
    uncertainty = (
        ""
        if simulation.uncertainty is None
        else _element_xml(
            UNCERTAINTY_ELEMENT, simulation.uncertainty, _UNCERTAINTY_ATTRIBUTES
        )
    )
    steady_state = (
        ""
        if simulation.steady_state is None
        else _element_xml(
            STEADY_STATE_ELEMENT,
            simulation.steady_state,
            {
                attribute: name
                for attribute, name in _STEADY_STATE_ATTRIBUTES.items()
                if getattr(simulation.steady_state, name)
                != PanelSteadyState.model_fields[name].default
            },
        )
    )
    changes = "".join(_change_xml(change) for change in simulation.changes)
    # a simulation from 0, every simulation of a panel before the start of a
    # simulation was declared, carries no `start`, so its annotation is the
    # one it was
    names = {
        attribute: name
        for attribute, name in _SIMULATION_ATTRIBUTES.items()
        if (name != "start" or simulation.start != 0.0)
        and (name != "output" or simulation.output != "grid")
        and (name != "time_shift" or simulation.time_shift != 0.0)
        and (name != "seed" or simulation.seed is not None)
    }
    times = (
        {"times": " ".join(repr(float(time)) for time in simulation.times)}
        if simulation.times
        else None
    )
    return _element_xml(
        SIMULATION_ELEMENT,
        simulation,
        names,
        preinit + derived + dosing + uncertainty + steady_state + changes,
        extra=times,
    )


def _change_xml(change: PanelChange) -> str:
    """Get the XML of a `change` element, its state the `at` children.

    A change of a number and of no state is the element it was when changes
    were first written, of a `time`, a `target` and a `value`.
    """
    value = (
        f"formula={quoteattr(change.formula)}"
        if change.formula is not None
        else f"value={quoteattr(repr(change.value))}"
    )
    at = "".join(
        f"<{AT_ELEMENT} knob={quoteattr(knob)} value={quoteattr(repr(float(v)))}/>"
        for knob, v in (change.at or {}).items()
    )
    element = (
        f"<{CHANGE_ELEMENT} time={quoteattr(repr(change.time))} "
        f"target={quoteattr(change.target)} {value}"
    )
    return f"{element}/>" if not at else f"{element}>{at}</{CHANGE_ELEMENT}>"


def _data_xml(data: PanelData) -> str:
    """Get the XML of a `data` element, its rows and its state its children."""
    select = "".join(
        f"<{SELECT_ELEMENT} column={quoteattr(column)} "
        + (
            f'{SELECT_MISSING}="true"/>'
            if value is None
            else f"value={quoteattr(value)}/>"
        )
        for column, value in (data.sel or {}).items()
    )
    at = "".join(
        f"<{AT_ELEMENT} knob={quoteattr(knob)} value={quoteattr(str(value))}/>"
        for knob, value in (data.at or {}).items()
    )
    return _element_xml(DATA_ELEMENT, data, _DATA_ATTRIBUTES, select + at)


def _knob_xml(knob: Knob) -> str:
    """Get the XML of a `knob` element, its choices the `option` children."""
    options = "".join(
        _element_xml(OPTION_ELEMENT, choice, _CHOICE_ATTRIBUTES)
        for choice in knob.choices
    )
    return _element_xml(
        KNOB_ELEMENT,
        knob,
        _KNOB_ATTRIBUTES,
        options,
        extra={"optional": "true"} if knob.optional else None,
    )


def _element_xml(
    name: str,
    part: _Part,
    names: Mapping[str, str],
    children: str = "",
    extra: Mapping[str, str] | None = None,
) -> str:
    """Get the XML of the element of a panel or of one of its parts.

    Args:
        name: the name of the element.
        part: the panel or the part of it the attributes are read from.
        names: the field of every attribute, by the attribute.
        children: the XML of the children of the element, none without.
        extra: attributes which are no field of the part, by their name, after
            the fields; none without.

    Returns:
        The element; a field which is `None`, empty or `False` is no
        attribute, so it is read back as the default of its field.
    """
    attributes = "".join(
        f" {attribute}={quoteattr(str(value))}"
        for attribute, field in names.items()
        if (value := getattr(part, field)) is not None
        and value != ""
        and value is not False
    )
    attributes += "".join(
        f" {attribute}={quoteattr(value)}" for attribute, value in (extra or {}).items()
    )
    if not children:
        return f"<{name}{attributes}/>"
    return f"<{name}{attributes}>{children}</{name}>"
