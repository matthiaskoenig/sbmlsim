"""The static bundle of the panels of a model, `panelbundle/8`.

    python -m sbmlsim.serve --model ID=REFERENCE [...] --export DIR

A page whose panels run without a server, e.g. on GitHub Pages, answers the
routes of the service inside the page from a bundle: the bodies the service
answers for the app, the declaration and the study data of every panel, and
for every panel the recipe of its simulation, which an engine in the browser
(sbmlsim-core) runs on the SBML of the bundle. The bundle is written by the
export of `export_bundles` into `DIR/<model id>/`:

    DIR/<model id>/bundle.json
    DIR/<model id>/models/<variant>/model.xml
    DIR/<model id>/models/<population model key>/model.xml

and is built from what the service has (`build_bundle`), so it carries the very
bodies the routes answer: the registry of the service and its checks
(`sbmlsim.serve.runner.ModelRegistry.of`), the app of `AppResponse.of`, the
declaration of `sbmlsim.panel.panel_payload`, the study data of
`sbmlsim.serve.data.panel_data` in the units of `PanelRunner.units`, and the
units, the factors and the x of a run as the runner resolves them
(`knob_unit`, `knob_conversion`, `curve_factor`, `delivered_times`).

The answers are keyed by the query `variant` of a request: every variant the
app is served in (`ModelEntry.app_variants`), the default variant first and
alone for a model without an app. The `variant` of the bundle is its default
variant, whose answers a request without a variant gets: a reader resolves the
empty query to it, and the bundle carries those answers once. A model whose
request without a variant is answered otherwise than one which names its
default variant, e.g. by a panel of the default variant which runs on another
variant (`PanelSimulation.variant`, which a request naming a variant
overrides), has no bundle, since a reader answers both alike. The answers of
the default variant under the empty key as well made `panelbundle/5`, whose
reader looked the answers up by the query alone; `panelbundle/6` carries them
once, which an endpoint of `panelbundle/5` refuses, and an endpoint of
`panelbundle/6` refuses a bundle of `panelbundle/5`, which names no variant.
`panelbundle/7` adds the seed of the run of a panel which declares one (`seed`),
which an endpoint of `panelbundle/6` would run without, so the draws of distrib
of its model without their seeds and the ties of its events in another order:
an endpoint of `panelbundle/6` refuses a bundle of `panelbundle/7`, and the
other way round. `panelbundle/8` adds the fitted noise of the observations of
the curves of an uncertainty (`noise` of `uncertainty`, see
`sbmlsim.serve.runner.panel_noise`), whose prediction bands the reader answers
next to the band of the draws, which an endpoint of `panelbundle/7` would drop:
it refuses a bundle of `panelbundle/8`, and the other way round.

Nothing of the semantics of a simulation is left to the reader of the bundle:
the run of a panel names the model it runs on, its times, its curves with the
factor from the unit of the model to the delivered one and its knobs with the
target each sets, the factor and the offset into the unit of the target and
the parameter of the model the formulas of the derived targets read; the
offset is 0 but for a knob in a unit with an offset, e.g. a temperature in
°C, whose target holds a temperature (`knob_conversion`). Every run of a
variant runs on one SBML (`_variant_sbml`): the SBML of the variant as sbmlsim
loads it (`SBMLModel.sbml`, flattened), and for a variant whose panels derive
targets that SBML with a constant parameter `panel_knob__<knob id>` per knob a
formula reads, the selector `panel_derived` (0) and an initial assignment of
every derived target to the piecewise of the formula of every set of derived
targets which derives it, where the selector is the number of the set, else
its value in the model, as MathML written from the parse tree of the formula
(`sbmlsim.simulator.formula.formula_mathml`) into the text of the SBML, every
number the double of its text. A model key names the runs of one set of
derived targets, the variant without one and `<variant>-<12 hex digits>` with
one, and carries their selections; the keys of a variant name its one SBML
and compiled model (`sbml`, `compiled`), and variants of one SBML share it. A
run of a set carries the selector at its number in its `preinit`. A value `v`
of a knob sets its target to `v * factor + offset` and its parameter to `v`,
the pre-initialization of a point is these together with the `preinit` of the
run, and the initial assignments compute the derived targets from the
parameters, as the service computes them from the numbers of the knobs; a
target which a knob sets before the initialization keeps that value. A
derived target which a rate rule changes starts its integration at its
initial assignment, as it starts at the value the service sets before the
initialization; the variable of an assignment rule and an entity an algebraic
rule determines are no derived targets (`sbmlsim.panel_sbml.rule_variables`).

A map panel (`sbmlsim.panel.MapPanel`) and a simulation of a live figure
(`sbmlsim.panel.LiveFigure`) run as panels (`MapPanel.run_panel`,
`LiveFigure.run_panel`), so the bundle carries the recipe of their runs as it
carries the one of a panel: under `maps` the declaration and the `run` of
every map panel, under `figures` the declaration and the `runs` of every
simulation of every live figure by its key, which runs on the variant its
simulation names, as the service runs it. A run carries the `start` of its
simulation and its timed `changes` as `[time, target, value]` in the units of
the model, which set their target in the state before them at their time, the
changes of one time together, and its `output`: `grid` with no changes is the
`points + 1` times of the grid, each once, interpolated (the state after a
dose at its time), as a panel has always run; every other run outputs exactly
the times sbmlsim simulates, the grid with the times of the changes after the
start for `grid`, its `times` for `times` and the steps of the integrator for
`steps`, a time of a change after the start as two rows, the state before the
change and the state after it, which the `x` of the run lists twice (`x` is
`null` for the steps of the integrator, whose times the integration decides,
and which a reader multiplies by the `x_factor` of the run, the factor from
the time unit of the model to the unit of the x).
A run carries the `steady_state` its simulation starts from
(`sbmlsim.panel.PanelSimulation.steady_state`), `null` for none, else
`{absolute_tolerance, relative_tolerance, max_time}`: the model is
pre-initialized with the pre-initialization of the point and integrated to
the steady state of that condition, which a reader sends as the
`steady_state` of the request of every point (`{preinit: [], ...}`), so a
knob of the condition equilibrates again and a condition without a steady
state is a failed point. It carries the `x_shift`, the `time_shift` of its
simulation in the time unit of the model, which is added to the time of the
result: the `x` of an exact output carries it, and a reader of the steps of
the integrator delivers `(t + x_shift) * x_factor`, the sum first and then the
conversion, as the service shifts the time of a result and converts it.
A run of a panel which declares a seed (`sbmlsim.panel.PanelSimulation.seed`)
carries it as its `seed`, which the draws of distrib of its model come from:
the service runs a panel as a scan of the seed, so a reader sends the point
`i` of its run the seed `child_seed(seed, i)`
(`sbmlsim.simulation.definition.child_seed`, the seed itself for the point
0), the point `i` of a grid, the
draw `g * draws + d` of the band of the point `g` of a grid, the patient `i`
of a population. A simulation of a live figure carries the seed of its point
of the experiment. A panel of a model with draws without a seed has no
bundle, as the service refuses it (`check_seed`).
The changes of a formula and the changes of a state of the knobs
(`sbmlsim.panel.PanelChange.formula`, `PanelChange.at`) are the `forms` of a
run, `{time, target, constant, terms, at, when}`, which only a run of them
carries: a formula as the form `constant + Σ factor * value(selection)` the
engine evaluates from its state just before the change, exactly the
operations of the formula (`sbmlsim.simulator.formula.linear_forms`, a
formula of another shape is no bundle and is refused when the service starts),
its constant and factors numbers or trees of the knobs a reader computes at
their values (`sbmlsim.simulator.formula.FormConstant`, any operation of the
math of the knobs and numbers, `form_constant_value`), and a number of a state
a form without terms; a form belongs to the state of its `at` and, where its
`when` is not `null`, to the states of the knobs at which that tree is not 0:
a formula which is a `piecewise` of the knobs, e.g. a loading dose
`piecewise(loading, loading > 0, PODOSE)`, is one form per value under the
condition which chooses it, so one of them applies at every state. The times
of the changes of every state are rows of every state, a state without a
change at such a time that row twice.
A curve of a linear conversion (`sbmlsim.panel.LinearConversion`) carries its
`conversion`, `{factor, offset}`: its value is the selection times its factor,
then times the factor of the conversion plus its offset.
A live figure carries no curve of a run: the `x` and the `y` of its bound
elements are empty, which a page fills from its runs. The runs of a live
figure keep the selections its bindings read in the units of the model, and
its `bindings` carry per bound element the formulas of its `x` (`null` for the
time of the run), `y` and `yerr` (`null` for none) as `{tree, factor, unit}`:
the tree of the formula (`sbmlsim.simulator.formula.formula_tree`), which a
page evaluates row by row on the curves of its run, the factor into the unit
of its axis and that unit (`sbmlsim.live.binding_formula`). A binding of
points (`sbmlsim.panel.LiveBinding.points`, its time `at` in the declaration)
is evaluated on one row of the run of every point, the last row whose time
with the shift is `at`, and its formulas are compiled against the model of
its first point, every point of one variant. The steady states, the shifts
and the curves of points made the contract `panelbundle/3`, and the forms of
a condition of the knobs (`when`) and the constants of every operation of the
knobs make `panelbundle/4`, which an endpoint of `panelbundle/3` refuses,
since it would run every form of a `piecewise` at once; its declarations are
of `panel/2`.

A panel which declares an uncertainty (`sbmlsim.panel.PanelUncertainty`) also
carries its sample: the parameters of the model which have a distrib
distribution and one vector of `max_draws` draws per parameter, drawn as the
service draws them (`uncertainty_dimension`, a Latin hypercube of the seed the
panel declares), in the units of the model. A reader runs the draws it was
asked for, which are the first ones of that sample, and reduces them to the
band itself: a prefix of a Latin hypercube is a sample of its own, so the band
settles as a reader asks for more draws instead of jumping.

A population panel (`sbmlsim.panel.PopulationPanel`) is carried under
`populations`: its declaration (`sbmlsim.panel.population_payload`,
`populationpanel/1`) and its `run`, the recipe of its run panel
(`PopulationPanel.run_panel`: the selections its scalars read and the curve
`panel_draw__<name>` of every draw, in the units of the model) on the model
key of its population SBML (`sbmlsim.serve.population.population_sbml`), the
one the service runs, `<variant>-<12 hex digits>`, whose SBML is a directory
of its own named by the key and whose absolute tolerances are the ones of the
warm model of the population SBML, since its targets give its states other
initial values than the variant gives them. The parameter of a knob of the run
is the one of the population SBML of every knob a formula of the population
reads, and the run adds:

- `known`: the parameter of the flag of every optional knob a formula reads,
  by the id of the knob, 1 for a knob a request gives a value and 0 for an
  unknown one, whose formulas read its default;
- `scores`: the `parameters` of the scores in their order and their `values`,
  one row of `k` doubles per patient (`population_scores`), the patients of
  the service, which a reader sets before the initialization of each patient;
- `draws`: the selection of the curve of every draw by its name, whose value
  is the first row of that curve;
- `scalars`: per scalar in its order its `id`, its `tree`
  (`sbmlsim.simulator.formula.scalar_tree`), the `factor` from its derived
  unit to the unit it is delivered in and that `unit` (`scalar_units`): a
  reader evaluates the tree on the rows of the run of every patient, the
  times of the rows the output times of the run, a time of a change after the
  start twice, as `sbmlsim.simulator.formula.scalar_values` evaluates it, an
  earlier scalar read in its derived unit, and multiplies the result by the
  factor where it is not 1;
- `scan`: the `knob` of the scan and its `values`, one request per value.

A patient is one point of the run at the state of the knobs (the knob of the
scan at its value, a knob of a request at its value, every other at its
default) with its scores and flags, so its draws, its targets and its
integration are the ones of the service by their bits. The populations make
the contract `panelbundle/5`, which an endpoint of `panelbundle/4` refuses.

The settings of the integrator are the ones of the simulator of the project
in the names of sbmlsim-core, and the absolute tolerance of every state is the
one the project's settings give it in the engine core
(`SBMLModel.request_settings`).

A bundle runs on sbmlsim-core. Its
recipe is no plan and reaches no executor, so the refusals of
`sbmlsim.simulator.executor_core.check_supported`, which every plan of the
engine passes, do not reach it; none of them is one a declaration of a panel
can hit.

This module imports neither fastapi nor uvicorn: the export runs in an install
without the extra `web`.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final
from xml.dom import minidom

import libsbml
import numpy as np

import sbmlsim
from sbmlsim.atomic import atomic_directory
from sbmlsim.fit.error_model import ObservationNoise
from sbmlsim.hashing import canonical_json_sha256
from sbmlsim.model.model_sbml import SBMLModel
from sbmlsim.model.tolerances import AbsoluteTolerance
from sbmlsim.panel import (
    LiveFigure,
    Panel,
    PopulationPanel,
    live_payload,
    map_payload,
    panel_payload,
    population_payload,
)
from sbmlsim.panel_sbml import rule_variables
from sbmlsim.population.symbols import KNOWN_SYMBOL
from sbmlsim.serve.augment import (
    KEY_DIGITS,
    KNOB_PREFIX,
    check_target,
    children,
    elements,
    math_body,
    model_dom,
    model_value,
    number,
)
from sbmlsim.serve.data import panel_data
from sbmlsim.serve.payload import AppResponse, PanelDataResponse, SeriesPayload
from sbmlsim.serve.runner import (
    ModelEntry,
    ModelRegistry,
    PanelRunner,
    X,
    check_seed,
    curve_factor,
    delivered_times,
    knob_conversion,
    knob_factor,
    knob_unit,
    output_rows,
    output_times,
    panel_curve_units,
    panel_noise,
    time_factor,
    time_unit,
)
from sbmlsim.simulation.sampling.model_distributions import ModelDistributions
from sbmlsim.simulator.formula import (
    MATHML_NS,
    LinearForm,
    compile_formula,
    formula_mathml,
    linear_forms,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BUNDLE_FILE",
    "CONTRACT",
    "DEFAULT_SETTINGS",
    "MODELS_DIR",
    "SBML_FILE",
    "SELECTOR",
    "Bundle",
    "build_bundle",
    "export_bundles",
    "write_bundle",
]

#: the version of the contract of a bundle, in its `bundle.json`
CONTRACT: Final = "panelbundle/8"
#: the file of a bundle which holds its answers and its models
BUNDLE_FILE: Final = "bundle.json"
#: the directory of the models of a bundle, one directory per SBML
MODELS_DIR: Final = "models"
#: the SBML of a model of a bundle, in the directory of its key
SBML_FILE: Final = "model.xml"
#: the parameter which selects the derived targets of a run in the model of a
#: variant, 0 for none, see `_variant_sbml`
SELECTOR: Final = "panel_derived"

#: the settings of the integrator of sbmlsim-core which a project does not
#: set, the defaults of `sbmlsim.simulator.Simulator` and of CVODE
DEFAULT_SETTINGS: Final[Mapping[str, Any]] = {
    "relative_tolerance": 1e-10,
    "absolute_tolerance": {"scalar": AbsoluteTolerance().smallest()},
    "maximum_num_steps": 20000,
    "maximum_time_step": 0.0,
    "initial_time_step": 0.0,
    "stiff": True,
    "linear_solver": "auto",
    "jacobian": "auto",
}

#: the settings of the integrator which the recipe of a model carries, by
#: the names of sbmlsim-core
_CORE_SETTINGS: Final = frozenset(
    {"maximum_num_steps", "maximum_time_step", "initial_time_step", "stiff"}
)


@dataclass(frozen=True)
class Bundle:
    """The bundle of a model, see the module.

    Attributes:
        model: the id of the model, the directory of the bundle.
        content: the content of `bundle.json`.
        sbml: the SBML of every model of the bundle, by its directory in
            `MODELS_DIR`: one per distinct SBML of the variants, which the
            `sbml` and `compiled` of every model key of a variant name (the
            name of the first variant of that SBML), and the population SBML
            of every population panel, in the directory of its model key.
    """

    model: str
    content: Mapping[str, Any]
    sbml: Mapping[str, str]


@dataclass
class _BundleModel:
    """A model key of a bundle while it is built.

    Attributes:
        variant: the variant whose SBML it runs on, see `_VariantModel`, or
            whose SBML its population SBML is built from.
        tolerances: the absolute tolerance of every state by its id.
        selections: the selections of the curves of the panels run on it.
        folder: the directory of its own SBML in `MODELS_DIR`, the model key
            of a population (`_Models.sbml`); `None` for a model key of a
            variant, which runs on the SBML of its variant.
    """

    variant: str
    tolerances: Mapping[str, float]
    selections: set[str] = field(default_factory=set)
    folder: str | None = None


@dataclass
class _DerivedSet:
    """A set of derived targets of the panels of a variant, see `_variant_sbml`.

    Attributes:
        number: the value of the selector which selects it, from 1 on.
        formulas: the MathML of the formula of every derived target, by the
            target, over the parameters of the knobs.
    """

    number: int
    formulas: Mapping[str, str]


@dataclass
class _VariantModel:
    """The SBML of a variant while a bundle is built, see `_variant_sbml`.

    Every model key of a variant runs on one SBML: the SBML of the variant with
    the parameters of the knobs and the derived targets of every set of
    derived targets of its panels, which a selector chooses.

    Attributes:
        sbml: the SBML of the variant, as sbmlsim loads it.
        parameters: the parameter of every knob a formula reads, by the id of
            the knob.
        defaults: the value of every parameter of a knob, by its id, the
            default of the first knob of its id; a run of a set which reads
            the knob sets it.
        selector: the id of the selector, `None` for a variant without
            derived targets.
        sets: the sets of derived targets by their model key, in the order of
            their numbers.
    """

    sbml: str
    parameters: dict[str, str] = field(default_factory=dict)
    defaults: dict[str, float] = field(default_factory=dict)
    selector: str | None = None
    sets: dict[str, _DerivedSet] = field(default_factory=dict)


@dataclass
class _Models:
    """The models of a bundle while it is built.

    Attributes:
        keys: the model keys of the runs, by the key.
        variants: the SBML every key of a variant runs on, by the variant.
        sbml: the population SBML of every population, by its model key, the
            directory of its SBML.
    """

    keys: dict[str, _BundleModel] = field(default_factory=dict)
    variants: dict[str, _VariantModel] = field(default_factory=dict)
    sbml: dict[str, str] = field(default_factory=dict)


@dataclass
class _Reads:
    """What the build of a bundle reads of its models, read once per bundle.

    The panels of a model run on few models and the SBML of a large model
    takes about 0.1 s to parse, more than everything else of the run of a
    panel, so a bundle parses the SBML of a variant once for the ids of its
    elements (`_knob_parameters`) and once for its distributions
    (`ModelDistributions`), and draws the sample of an uncertainty once per
    seed and number of draws, which all its panels share. It lives as long as
    the build of one bundle, so a model which is rewritten between two builds
    is read again.

    Attributes:
        documents: the document of the SBML of every warm model, by its SBML;
            read and never written into.
        distributions: the distributions of every SBML file, by its path.
        samples: the sample of an uncertainty by the path of the SBML, the
            draws and the seed, see `_uncertainty`.
        tolerances: the absolute tolerance of every state of an SBML file by
            its path, see `_tolerances`, which the models of the derived
            targets of a variant share.
    """

    documents: dict[str, libsbml.SBMLDocument] = field(default_factory=dict)
    distributions: dict[Path, ModelDistributions] = field(default_factory=dict)
    samples: dict[tuple[Path, int, int], tuple[list[str], list[list[float]]]] = field(
        default_factory=dict
    )
    tolerances: dict[Path, dict[str, float]] = field(default_factory=dict)

    def document(self, sbml: str) -> libsbml.SBMLDocument:
        """Get the document of an SBML, parsed on its first use.

        Raises:
            ValueError: for SBML without a model.
        """
        doc = self.documents.get(sbml)
        if doc is None:
            doc = self.documents[sbml] = _document(sbml)
        return doc

    def model_distributions(self, path: Path) -> ModelDistributions:
        """Get the distributions of the parameters of an SBML file, read on its first use.

        Raises:
            ValueError: see `ModelDistributions.read`.
        """
        read = self.distributions.get(path)
        if read is None:
            read = self.distributions[path] = ModelDistributions.read(path)
        return read

    def model_tolerances(self, model: SBMLModel, path: Path) -> dict[str, float]:
        """Get the absolute tolerances of an SBML file, see `_tolerances`."""
        tolerances = self.tolerances.get(path)
        if tolerances is None:
            tolerances = self.tolerances[path] = _tolerances(model)
        return tolerances


def export_bundles(registry: ModelRegistry, out: Path) -> list[Path]:
    """Write the bundle of every model of a registry, see the module.

    Args:
        registry: the models, see `ModelRegistry.of`.
        out: the directory of the bundles, created if it does not exist.

    Returns:
        The directory of every bundle, `out/<model id>`, in the order of the
        registry.

    Raises:
        ValueError: for a panel the bundle cannot carry, see `build_bundle`.
    """
    out.mkdir(parents=True, exist_ok=True)
    runner = PanelRunner(registry)
    created = datetime.now(UTC)
    written = []
    for model_id in registry.ids():
        bundle = build_bundle(registry, model_id, runner=runner, created=created)
        written.append(write_bundle(bundle, out))
        logger.info("The bundle of the model '%s' is written.", model_id)
    return written


def write_bundle(bundle: Bundle, out: Path) -> Path:
    """Write a bundle into `out/<model id>`, which it replaces as a whole.

    The directory is written atomically, so a bundle is complete or the one
    before it, and an earlier export, the compiled models of sbmlsim-core
    included, is replaced: a compiled model of another SBML would be wrong.

    Args:
        bundle: the bundle.
        out: the directory of the bundles, which must exist.

    Returns:
        The directory of the bundle.

    Raises:
        ValueError: for a number which is not finite, which JSON does not
            carry, and for a model id which is no name of a directory.
    """
    if bundle.model in ("", ".", "..") or Path(bundle.model).name != bundle.model:
        raise ValueError(
            f"The model id '{bundle.model}' is no name of a directory, which its "
            f"bundle is written into."
        )
    try:
        text = json.dumps(bundle.content, indent=1, ensure_ascii=False, allow_nan=False)
    except ValueError as err:
        raise ValueError(
            f"The bundle of the model '{bundle.model}' carries a number which is "
            f"not finite: {err}"
        ) from err
    path = out / bundle.model
    with atomic_directory(path) as directory:
        # every line end LF, so the files and the hashes of their SBML are the
        # ones of every platform: the text mode of windows would write CRLF
        (directory / BUNDLE_FILE).write_text(
            f"{text}\n", encoding="utf-8", newline="\n"
        )
        for key, sbml in bundle.sbml.items():
            folder = directory / MODELS_DIR / key
            folder.mkdir(parents=True)
            (folder / SBML_FILE).write_text(sbml, encoding="utf-8", newline="\n")
    return path


def build_bundle(
    registry: ModelRegistry,
    model_id: str,
    *,
    runner: PanelRunner | None = None,
    created: datetime | None = None,
    stamped: bool = True,
) -> Bundle:
    """Build the bundle of a model of a registry, see the module.

    Args:
        registry: the models, see `ModelRegistry.of`.
        model_id: the id of the model.
        runner: the runner whose warm models resolve the units, a new one of
            the registry without.
        created: the time of the export, now without.
        stamped: whether the bundle records the time of its export
            (`created`); a bundle without is the same for the same models,
            versions and declarations, as the web app of a model is
            (`sbmlsim.webapp`).

    Returns:
        The bundle.

    Raises:
        UnknownModel: for a model which is not in the registry.
        ValueError: naming the panel, for a unit which is no factor of the
            unit of the model; naming the target, for a derived target which
            is no parameter or compartment of the model or which an
            assignment or an algebraic rule gives the value of; the errors of
            the population SBML of a population panel
            (`PanelRunner.population_model`), which the service refuses when
            it starts; naming what differs, for a model whose request without
            a variant is answered otherwise than one which names its default
            variant, see the module.
    """
    runner = PanelRunner(registry) if runner is None else runner
    entry = registry.entry(model_id)
    reads = _Reads()
    models = _Models()
    answers: dict[str, Any] = {}
    queries: list[str | None] = [None]
    queries += [name for name in entry.app_variants() if name is not None]
    for query in queries:
        declared = entry.project.load_app()
        app = (
            None
            if declared is None
            else AppResponse.of(
                declared,
                entry.shared(query),
                entry.pages(query),
                entry.variant_name(query) or "",
                entry.information_figure(),
                entry.columns(query),
            ).model_dump(mode="json")
        )
        panels = {
            panel.id: {
                "declaration": panel_payload(panel),
                "data": _data(runner, entry, panel, query),
                "run": _run(runner, entry, panel, query, models, reads),
            }
            for panel in entry.project.panels_of(query).values()
        }
        maps = {
            one.id: {
                "declaration": map_payload(one),
                "run": _run(runner, entry, one.run_panel(), query, models, reads),
            }
            for one in entry.project.maps_of(query).values()
        }
        populations = {
            one.id: {
                "declaration": population_payload(one),
                "run": _population(runner, entry, one, query, models),
            }
            for one in entry.project.populations_of(query).values()
        }
        figures: dict[str, Any] = {}
        for figure_id in entry.project.live_figures_of(query):
            figure = entry.live(figure_id, query)
            # every simulation runs on the variant it names, which the
            # derivation of the figure resolved, as the service runs it
            figures[figure_id] = {
                "declaration": live_payload(figure),
                "runs": {
                    key: _run(runner, entry, figure.run_panel(key), None, models, reads)
                    for key in figure.simulations
                },
                "bindings": _bindings(runner, entry, figure),
            }
        answers[query or ""] = {
            "app": app,
            "panels": panels,
            "maps": maps,
            "figures": figures,
            "populations": populations,
        }
    default = _default_variant(entry, answers)
    settings = _settings(entry)
    # one SBML per variant, which every model key of the variant runs on, and
    # one directory per SBML: variants of the same SBML share it
    folders: dict[str, str] = {}
    sbml: dict[str, str] = {}
    for variant, held in models.variants.items():
        text = _variant_sbml(held)
        folder = next((name for name, one in sbml.items() if one == text), variant)
        sbml.setdefault(folder, text)
        folders[variant] = folder
    # a population SBML in the directory of its model key
    for key, text in models.sbml.items():
        if key in sbml:
            raise ValueError(
                f"The population SBML '{key}' of the model '{entry.id}' is no bundle: "
                f"its directory is the one of the variant '{key}'."
            )
        sbml[key] = text
    content = {
        "contract": CONTRACT,
        "model": entry.id,
        "title": entry.title,
        "sbmlsim": sbmlsim.__version__,
        "variant": default,
        "answers": answers,
        "models": {
            key: {
                "sbml": f"{MODELS_DIR}/{_folder(model, folders)}/{SBML_FILE}",
                "compiled": f"{MODELS_DIR}/{_folder(model, folders)}",
                "variant": model.variant,
                "selections": sorted(model.selections),
                "settings": settings,
                "absolute_tolerances": dict(model.tolerances),
            }
            for key, model in models.keys.items()
        },
    }
    if stamped:
        content["created"] = (created or datetime.now(UTC)).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
    return Bundle(
        model=entry.id,
        content=content,
        sbml=sbml,
    )


#: the answers a bundle carries per variant by their id, by their key and as a
#: reader names one of them
_PARTS: Final = {
    "panels": "panel",
    "maps": "map panel",
    "figures": "live figure",
    "populations": "population panel",
}


def _default_variant(entry: ModelEntry, answers: dict[str, Any]) -> str:
    """Get the variant whose answers a request without a variant gets, once.

    The answers of a request without one, the empty key, are taken out of
    `answers`: they are the ones of the default variant, which a reader of the
    bundle resolves the empty query to.

    Args:
        entry: the model.
        answers: the answers of the bundle by the query, the empty key for a
            request without a variant; it is taken out.

    Returns:
        The default variant of the model, a key of `answers`.

    Raises:
        ValueError: for a model whose request without a variant is answered
            otherwise than one which names its default variant, naming what
            differs, see the module.
    """
    unnamed = answers.pop("")
    variant = entry.variant_name(None)
    if variant is None or variant not in answers:
        raise ValueError(
            f"The model '{entry.id}' has no bundle: its default variant "
            f"'{variant}' is no variant of its app."
        )
    named = answers[variant]
    if named == unnamed:
        return variant
    differs = []
    for key in sorted(set(unnamed) | set(named)):
        ours, theirs = unnamed.get(key), named.get(key)
        if ours == theirs:
            continue
        if (
            key not in _PARTS
            or not isinstance(ours, dict)
            or not isinstance(theirs, dict)
        ):
            differs.append(f"the {key}")
            continue
        differs += [
            f"the {_PARTS[key]} '{one}'"
            for one in sorted(set(ours) | set(theirs))
            if ours.get(one) != theirs.get(one)
        ]
    raise ValueError(
        f"The model '{entry.id}' has no bundle: a request without a variant is "
        f"answered otherwise than one which names its default variant "
        f"'{variant}' ({', '.join(differs)}), and a bundle answers both alike. "
        "A panel of the default variant which names another variant in its "
        "simulation runs on that variant only for a request without a variant: "
        "remove the variant from its simulation, declare the panel in that "
        "variant, or make that variant the default one."
    )


def _folder(model: _BundleModel, folders: Mapping[str, str]) -> str:
    """Get the directory of the SBML of a model key in `MODELS_DIR`.

    Args:
        model: the model key.
        folders: the directory of the SBML of every variant, by the variant.

    Returns:
        The directory of its own SBML for a population, else the one of the
        SBML of its variant.
    """
    return model.folder if model.folder is not None else folders[model.variant]


def _data(
    runner: PanelRunner, entry: ModelEntry, panel: Panel, query: str | None
) -> dict[str, Any]:
    """Get the body of the study data of a panel, as the route answers it.

    Args:
        runner: the runner, whose models resolve the units.
        entry: the model.
        panel: the declaration of the panel in the variant of the query.
        query: the variant of the query, `None` for none.

    Returns:
        The body of `GET .../panels/{panel}/data`.
    """
    if not panel.data:
        return PanelDataResponse(series=[]).model_dump(mode="json")
    units = runner.units(entry, panel, query)
    series = panel_data(entry, panel, units)
    return PanelDataResponse(
        series=[SeriesPayload.of(one) for one in series]
    ).model_dump(mode="json")


def _run(
    runner: PanelRunner,
    entry: ModelEntry,
    panel: Panel,
    query: str | None,
    models: _Models,
    reads: _Reads,
) -> dict[str, Any]:
    """Get the recipe of the simulation of a panel, and add its model.

    The bookkeeping of the model of a variant: the model key of the run on
    the SBML of its variant and its set of derived targets, whose selector
    the pre-initialization of the run carries, and the sample of its
    uncertainty; the recipe itself is `_recipe`. A map panel and a simulation
    of a live figure are run as their panels, see the module.

    Args:
        runner: the runner, whose models resolve the units.
        entry: the model.
        panel: the declaration of the panel in the variant of the query.
        query: the variant of the query, `None` for none.
        models: the models of the bundle, which the model key of the run and
            its set of derived targets are added to.
        reads: what the bundle has read of its models.

    Returns:
        The run, see the module.
    """
    project = entry.project
    # the variant which runs, as the service names it in its provenance
    variant = query or panel.simulation.variant or next(iter(project.variants))
    path = project.variant_path(variant).resolve()
    model = runner.model(entry, variant)
    held = models.variants.get(variant)
    if held is None:
        held = models.variants[variant] = _VariantModel(sbml=model.sbml)
    parameters, key, selected = _derived_set(held, model, panel, variant, reads)
    if key not in models.keys:
        models.keys[key] = _BundleModel(
            variant=variant, tolerances=reads.model_tolerances(model, path)
        )
    models.keys[key].selections.update(curve.id for curve in panel.curves)
    # the checks of the units and the limits of the panel a run makes
    runner.units(entry, panel, query)
    return _recipe(
        model,
        panel,
        variant=variant,
        key=key,
        parameters=parameters,
        model_sha256=runner.sha256(path),
        # the selector of the derived targets of the panel in the model of its
        # variant, which every run of another set leaves at 0
        preinit={} if selected is None else {str(held.selector): float(selected)},
        uncertainty=_uncertainty(
            panel,
            path,
            reads,
            panel_noise(entry.noise(), model, panel)
            if panel.simulation.uncertainty is not None
            else {},
        ),
    )


def _recipe(
    model: SBMLModel,
    panel: Panel,
    *,
    variant: str,
    key: str,
    parameters: Mapping[str, str],
    model_sha256: str,
    preinit: Mapping[str, float],
    uncertainty: dict[str, Any] | None,
) -> dict[str, Any]:
    """Get the recipe of the simulation of a panel on a model key, see the module.

    Args:
        model: the warm model the run integrates on, whose units resolve the
            ones of the run: the model of the variant, or the one of the
            population SBML of a population.
        panel: the panel, the run panel of a population.
        variant: the name of the variant which runs.
        key: the model key of the run.
        parameters: the parameter of the model of every knob a formula reads,
            by the id of the knob.
        model_sha256: the sha256 of the SBML which runs, as the service names
            it in its provenance.
        preinit: the values the model key adds to the pre-initialization of
            the simulation of the panel, e.g. the selector of its derived
            targets.
        uncertainty: the sample of the uncertainty of the panel, see
            `_uncertainty`.

    Returns:
        The run, see the module.

    Raises:
        ValueError: naming the panel, for a unit of a curve or a knob which is
            no factor of the unit of the model.
        SeedError: naming the panel and the draws, for a model with draws of
            distrib and a panel without a seed, which the service refuses as
            well (`check_seed`).
    """
    check_seed(model, panel)
    values = {
        target: float(value) for target, value in panel.simulation.preinit.items()
    }
    values.update(preinit)
    rows = output_rows(panel)
    # the unit of the x, which the steps of the integrator have as well
    x, x_unit = delivered_times(
        model,
        panel,
        model.Q(
            output_times(panel) if rows is None else rows,
            time_unit(model) or "dimensionless",
        ),
    )
    # the factor from the time of the model to the unit of the x, which a reader of the steps of
    # the integrator, whose times the integration decides, multiplies their times with
    (x_factor,), _ = delivered_times(
        model, panel, model.Q([1.0], time_unit(model) or "dimensionless")
    )
    units: dict[str, str | None] = {X: x_unit}
    curves: dict[str, Any] = {}
    delivered, _ = panel_curve_units(model, panel)
    for curve in panel.curves:
        try:
            factor = curve_factor(model, curve)
        except ValueError as err:
            raise ValueError(f"The panel '{panel.id}' is no bundle: {err}") from err
        curves[curve.id] = {"selection": curve.id, "factor": factor}
        if curve.conversion is not None:
            curves[curve.id]["conversion"] = {
                "factor": curve.conversion.factor,
                "offset": curve.conversion.offset,
            }
        units[curve.id] = delivered[curve.id].text or None
    knob_of = {knob.id: knob for knob in panel.knobs}
    doses = {dosing.dose for dosing in panel.simulation.dosing}
    knobs: dict[str, Any] = {}
    for knob in panel.knobs:
        try:
            factor, offset = (
                (None, None) if knob.target is None else knob_conversion(model, knob)
            )
            if knob.id in doses:
                # a dose is added to its target, by its factor alone
                knob_factor(model, knob)
        except ValueError as err:
            raise ValueError(f"The panel '{panel.id}' is no bundle: {err}") from err
        knobs[knob.id] = {
            "target": knob.target,
            "factor": factor,
            "offset": offset,
            "parameter": parameters.get(knob.id),
            "unit": knob_unit(model, knob),
        }
    forms = _forms(panel)
    return {
        "variant": variant,
        "model": key,
        "model_sha256": model_sha256,
        "start": float(panel.simulation.start),
        "end": float(panel.simulation.end),
        "points": panel.simulation.points,
        "x": None if rows is None else list(x),
        "x_factor": x_factor,
        "x_shift": float(panel.simulation.time_shift),
        "steady_state": (
            None
            if (steady := panel.simulation.steady_state) is None
            else {
                "absolute_tolerance": float(steady.absolute_tolerance),
                "relative_tolerance": float(steady.relative_tolerance),
                "max_time": float(steady.max_time),
            }
        ),
        "units": units,
        "curves": curves,
        "preinit": [[target, value] for target, value in sorted(values.items())],
        "changes": [
            [float(change.time), change.target, float(change.value)]
            for change in panel.simulation.changes
            if change.value is not None and not change.at
        ],
        **({"forms": forms} if forms else {}),
        "output": panel.simulation.output,
        "times": [float(time) for time in panel.simulation.times],
        "knobs": knobs,
        "dosing": [
            {
                "target": dosing.target,
                "dose": dosing.dose,
                "interval": dosing.interval,
                "interval_factor": time_factor(model, knob_of[dosing.interval]),
                "duration": dosing.duration,
                "duration_factor": (
                    None
                    if dosing.duration is None
                    else time_factor(model, knob_of[dosing.duration])
                ),
            }
            for dosing in panel.simulation.dosing
        ],
        "uncertainty": uncertainty,
        # the seed of the simulation, only in a run of a panel which declares one
        **({"seed": seed} if (seed := panel.simulation.seed) is not None else {}),
    }


def _population(
    runner: PanelRunner,
    entry: ModelEntry,
    panel: PopulationPanel,
    query: str | None,
    models: _Models,
) -> dict[str, Any]:
    """Get the recipe of a population panel, and add its population SBML.

    The run of a population is the recipe of its run panel
    (`sbmlsim.panel.PopulationPanel.run_panel`) on the model key of its
    population SBML, the one of the service
    (`sbmlsim.serve.runner.PanelRunner.population_model`), with the
    parameters of its knobs, and adds what a reader computes a patient and
    its scalars from, see the module.

    Args:
        runner: the runner, whose warm models are the ones of the service.
        entry: the model.
        panel: the population panel in the variant of the query.
        query: the variant of the query, `None` for none.
        models: the models of the bundle, which the model key of the
            population SBML and its SBML are added to.

    Returns:
        The run, see the module.

    Raises:
        ValueError: the errors of `PanelRunner.population_model` and of
            `_recipe`.
    """
    from sbmlsim.serve.population import population_scores, scalar_units

    variant = runner.population_variant(entry, panel, query)
    population, model = runner.population_model(entry, panel, variant)
    key = population.key
    if key not in models.keys:
        # the tolerances of the warm population model, which the service
        # integrates with: the initial values of its states are its own
        models.keys[key] = _BundleModel(
            variant=variant, tolerances=_tolerances(model), folder=key
        )
        models.sbml[key] = population.sbml
    run_panel = panel.run_panel()
    models.keys[key].selections.update(curve.id for curve in run_panel.curves)
    run = _recipe(
        model,
        run_panel,
        variant=variant,
        key=key,
        parameters=population.knobs,
        model_sha256=population.sha256,
        preinit={},
        uncertainty=None,
    )
    # the units of the scalars as the service resolves them, on the model of
    # the variant
    units = scalar_units(runner.model(entry, variant), panel)
    scores = population_scores(panel)
    return {
        **run,
        "known": {
            knob_id: population.known[KNOWN_SYMBOL.format(knob_id)]
            for knob_id in panel.compiled().optional
        },
        "scores": {
            "parameters": list(population.scores),
            "values": [[float(value) for value in row] for row in scores],
        },
        "draws": dict(population.draws),
        "scalars": [
            {
                "id": scalar.id,
                "tree": tree,
                "factor": units[scalar.id][1],
                "unit": units[scalar.id][0].text or None,
            }
            for scalar, tree in panel.scalar_trees()
        ],
        "scan": {
            "knob": panel.scan.knob,
            "values": [float(value) for value in panel.scan.values],
        },
    }


def _bindings(
    runner: PanelRunner, entry: ModelEntry, figure: LiveFigure
) -> dict[str, dict[str, Any]]:
    """Get the formulas of the bindings of a live figure, which a page evaluates.

    Every formula is its tree (`sbmlsim.simulator.formula.formula_tree`) and the
    factor from its unit in the units of the model into the unit of its axis
    (`sbmlsim.live.binding_formula`): a page evaluates the tree on the curves of
    its run, the selections in the units of the model, row by row, and
    multiplies the result by the factor where it is not 1, as the service
    does. The `x` of the time is `null`, the x of the run. A binding of points
    is compiled against the model of its first point, the model of every
    point.

    Args:
        runner: the runner, whose warm models resolve the units.
        entry: the model.
        figure: the live figure.

    Returns:
        By the id of every bound element its `x`, `y` and `yerr`, each
        `{tree, factor, unit}` (the unit it is delivered in) or `null`.

    Raises:
        ValueError: naming the figure, for a formula which no page evaluates
            and for a binding of simulations of different variants.
    """
    from sbmlsim.live import binding_formula

    out: dict[str, dict[str, Any]] = {}
    for binding in figure.bindings:
        # the declaration refuses simulations of different variants by their
        # names; the bundle refuses them as the variants they resolve to, the
        # models it compiles the formulas against
        variants = {
            entry.variant_name(figure.simulations[key].variant)
            for key in binding.simulations
        }
        if len(variants) > 1:
            raise ValueError(
                f"The live figure '{figure.id}' is no bundle: the element "
                f"'{binding.element}' is drawn by simulations of the variants "
                f"{sorted(map(str, variants))}; the formulas of a binding read the "
                f"selections of one model."
            )
        model = runner.model(entry, next(iter(variants)))
        recipes: dict[str, Any] = {}
        for name, formula, unit in (
            ("x", binding.x, binding.x_unit),
            ("y", binding.y, binding.unit),
            ("yerr", binding.yerr, binding.unit),
        ):
            if formula is None or formula == "time":
                recipes[name] = None
                continue
            try:
                one = binding_formula(model, formula, (), unit)
            except ValueError as err:
                raise ValueError(
                    f"The live figure '{figure.id}' is no bundle: {err}"
                ) from err
            recipes[name] = {"tree": one.tree, "factor": one.factor, "unit": one.unit}
        out[binding.element] = recipes
    return out


def _forms(panel: Panel) -> list[dict[str, Any]]:
    """Get the changes of a run which a reader evaluates: of a formula or of a state.

    A change of a formula is the linear form the engine core evaluates from
    the state just before the change (`sbmlsim.simulator.formula.linear_forms`,
    the `forms` of a change of the contract `simulation/1`), whose constant
    and factors may be trees of the knobs which a reader computes at the
    numbers of its knobs, a `piecewise` of the knobs one form per value under
    the condition (`when`) which chooses it, and a change of a number which
    belongs to a state of the knobs is the form of that number alone. A change
    belongs to the state of its `at`, every change without one to every state.

    Args:
        panel: the panel.

    Returns:
        The forms, `{time, target, constant, terms, at, when}` in the units of
        the model, in the order of the changes; none for a panel whose changes
        are numbers of every state, which the `changes` of the run carry.

    Raises:
        ValueError: naming the panel, the change and why, for a formula which
            is no linear form the engine evaluates as sbmlsim folds it, see
            `linear_forms`; a page could not run it as the service does.
    """
    knobs = [knob.id for knob in panel.knobs]
    forms: list[dict[str, Any]] = []
    for change in panel.simulation.changes:
        if change.formula is None and not change.at:
            continue
        if change.formula is None:
            linear = (LinearForm(constant=float(change.value or 0.0), terms=()),)
        else:
            try:
                linear = linear_forms(change.formula, knobs, float(change.time))
            except ValueError as err:
                raise ValueError(
                    f"The panel '{panel.id}' is no bundle: the change of "
                    f"'{change.target}' at {change.time}: {err}"
                ) from err
        at = {knob: float(value) for knob, value in (change.at or {}).items()}
        forms.extend(
            {
                "time": float(change.time),
                "target": change.target,
                "constant": form.constant,
                "terms": [[selection, factor] for selection, factor in form.terms],
                "at": at,
                "when": form.when,
            }
            for form in linear
        )
    return forms


def _uncertainty(
    panel: Panel,
    path: Path,
    reads: _Reads,
    noise: Mapping[str, ObservationNoise],
) -> dict[str, Any] | None:
    """Get the sample of the uncertainty of a panel, the draws of its band.

    The draws are the Latin hypercube of the distrib distributions of the
    parameters of the model, independent as those distributions are, and in
    the units of the model, so a reader sets a draw exactly as it sets the
    pre-initialization of a point. They are `max_draws` of them, the most a
    request may ask for, and a request for fewer runs the first ones.

    Args:
        panel: the declaration of the panel.
        path: the SBML of the variant the panel runs on.
        reads: what the bundle has read of its models, whose sample of the
            model, draws and seed the panels share.
        noise: the fitted noise of the observations of the curves of the
            panel which have one, `a` in the unit of the curve, see
            `sbmlsim.serve.runner.panel_noise`; the page answers their
            prediction bands as the service does.

    Returns:
        The sample, `None` for a panel which declares no uncertainty.

    Raises:
        ValueError: naming the panel, for a panel which declares one and a
            model whose parameters carry no distribution.
    """
    declared = panel.simulation.uncertainty
    if declared is None:
        return None
    try:
        read = reads.model_distributions(path)
        key = (path, declared.max_draws, declared.seed)
        sample = reads.samples.get(key)
        if sample is None:
            dimension = read.dimension(draws=declared.max_draws, seed=declared.seed)
            parameters = sorted(dimension.values)
            columns = [
                np.asarray(
                    getattr(
                        dimension.values[name], "magnitude", dimension.values[name]
                    ),
                    dtype=float,
                )
                for name in parameters
            ]
            rows = [[float(value) for value in row] for row in np.column_stack(columns)]
            sample = reads.samples[key] = (parameters, rows)
    except ValueError as err:
        raise ValueError(f"The panel '{panel.id}' is no bundle: {err}") from err
    parameters, rows = sample
    return {
        "fit": read.name,
        "level": declared.level,
        "seed": declared.seed,
        "default_draws": declared.draws,
        "max_draws": declared.max_draws,
        "parameters": list(parameters),
        "draws": [list(row) for row in rows],
        "noise": {curve: one.to_dict() for curve, one in noise.items()},
    }


def _derived_set(
    held: _VariantModel, model: SBMLModel, panel: Panel, variant: str, reads: _Reads
) -> tuple[dict[str, str], str, int | None]:
    """Add the derived targets of a panel to the model of its variant.

    Args:
        held: the model of the variant, which the parameters of the knobs the
            formulas read and the set of the derived targets are added to.
        model: the warm model of the variant.
        panel: the panel.
        variant: the name of the variant.
        reads: what the bundle has read of its models, whose document of the
            SBML of the model gives the ids it has.

    Returns:
        The parameter of every knob a formula of a derived target reads, by
        the id of the knob; the model key of the panel, the name of the
        variant for a panel without derived targets, else the name with the
        first `KEY_DIGITS` of the sha256 of its derived targets and the knobs
        they read with their defaults; and the number of the set of derived
        targets which the selector selects, `None` without.

    Raises:
        ValueError: naming the panel and the target, for a derived target
            which is no parameter or compartment of the model or which an
            assignment or an algebraic rule gives the value of
            (`sbmlsim.panel_sbml.rule_variables`, which the service checks
            alike); the variable of a rate rule is a derived target, whose
            initial assignment is the start of its integration.
    """
    derived = panel.simulation.derived
    if not derived:
        return {}, variant, None
    read = sorted({s for f in derived.values() for s in compile_formula(f).symbols})
    defaults = {knob.id: knob.default for knob in panel.knobs}
    digest = canonical_json_sha256(
        {
            "derived": sorted([target, formula] for target, formula in derived.items()),
            "knobs": {knob: float(defaults[knob]) for knob in read},
        }
    )
    key = f"{variant}-{digest[:KEY_DIGITS]}"
    sbml_model: libsbml.Model = reads.document(model.sbml).getModel()
    taken = {*held.parameters.values(), *([held.selector] if held.selector else [])}

    def free(name: str) -> str:
        """Get a free id of the prefix `name`, no id of the model or of the bundle."""
        candidate, suffix = name, 1
        while sbml_model.getElementBySId(candidate) is not None or candidate in taken:
            suffix += 1
            candidate = f"{name}_{suffix}"
        taken.add(candidate)
        return candidate

    for knob in read:
        if knob not in held.parameters:
            name = held.parameters[knob] = free(f"{KNOB_PREFIX}{knob}")
            held.defaults[name] = float(defaults[knob])
    parameters = {knob: held.parameters[knob] for knob in read}
    if key not in held.sets:
        ruled = rule_variables(sbml_model)
        formulas: dict[str, str] = {}
        for target, formula in derived.items():
            # the variable of a rate rule is derived: its initial assignment
            # is the start of its integration
            element = check_target(
                sbml_model,
                ruled,
                target,
                f"The derived target '{target}' of the panel '{panel.id}'",
            )
            unset = (
                not element.isSetValue()
                if isinstance(element, libsbml.Parameter)
                else not element.isSetSize()
            )
            if unset and sbml_model.getInitialAssignmentBySymbol(target) is None:
                # every other run of the variant runs on its value in the model
                raise ValueError(
                    f"The derived target '{target}' of the panel '{panel.id}' has no "
                    f"value and no initial assignment in the model, so the runs "
                    f"of its variant which do not derive it have no value of it."
                )
            formulas[target] = formula_mathml(formula, parameters)
        if held.selector is None:
            held.selector = free(SELECTOR)
        held.sets[key] = _DerivedSet(number=len(held.sets) + 1, formulas=formulas)
    return parameters, key, held.sets[key].number


def _variant_sbml(held: _VariantModel) -> str:
    """Get the SBML every model key of a variant runs on.

    The SBML of a variant without derived targets is the one sbmlsim loads.
    The SBML of a variant with derived targets adds a constant parameter
    `panel_knob__<knob id>` per knob a formula reads, the selector `SELECTOR`,
    0, and the initial assignment of every derived target to the piecewise of
    the formula of every set of derived targets which derives it, where the
    selector is the number of the set, and else to its value in the model (its
    initial assignment, or its value as a number): a run of a set sets the
    selector to its number and the parameters of its knobs, every other run
    leaves the selector at 0 and computes the model, so the panels, maps and
    live figures of a variant share one compiled model whatever they derive.
    A knob which sets a derived target sets it before the initialization,
    which no initial assignment of it overrides.

    The SBML is written into the text of the variant with the DOM of the
    standard library (`ModelDom.text`, the encoding of the text in its
    declaration), which keeps every number of it as its text: libsbml
    writes a double with 15 significant digits, which is not the double of a
    number of 17 digits. A formula is the MathML of
    `sbmlsim.simulator.formula.formula_mathml`, its numbers the doubles of
    their texts.

    Args:
        held: the model of the variant.

    Returns:
        The SBML.
    """
    if not held.sets:
        return held.sbml
    selector = str(held.selector)
    written = model_dom(held.sbml)
    dom, model, sbml_element = written.dom, written.model, written.element

    def math_element(name: str) -> minidom.Element:
        return dom.createElementNS(MATHML_NS, name)

    written.add_parameters([*held.defaults.items(), (selector, 0.0)])
    assignments = written.list_of("listOfInitialAssignments")
    branches: dict[str, list[tuple[int, str]]] = {}
    for one in held.sets.values():
        for target, formula in one.formulas.items():
            branches.setdefault(target, []).append((one.number, formula))
    for target, pieces in branches.items():
        piecewise = math_element("piecewise")
        for selected, formula in pieces:
            piece = math_element("piece")
            piece.appendChild(math_body(dom, formula))
            piece.appendChild(
                math_body(
                    dom,
                    f'<math xmlns="{MATHML_NS}"><apply><eq/><ci> {selector} </ci>'
                    f'<cn type="integer"> {selected} </cn></apply></math>',
                )
            )
            piecewise.appendChild(piece)
        otherwise = math_element("otherwise")
        piecewise.appendChild(otherwise)
        root = math_element("math")
        root.setAttribute("xmlns", MATHML_NS)
        root.appendChild(piecewise)
        assignment = next(
            (
                one
                for one in children(assignments, "initialAssignment")
                if one.getAttribute("symbol") == target
            ),
            None,
        )
        if assignment is None:
            otherwise.appendChild(number(dom, model_value(model, target)))
            assignment = sbml_element("initialAssignment")
            assignment.setAttribute("symbol", target)
            assignments.appendChild(assignment)
        else:
            # the initial assignment of the model, its MathML as written
            old = next(
                (
                    n
                    for n in elements(assignment)
                    if n.localName == "math" and n.namespaceURI == MATHML_NS
                ),
                None,
            )
            body = None if old is None else next(iter(elements(old)), None)
            if old is None or body is None:
                raise ValueError(
                    f"The initial assignment of '{target}' of the model has no math."
                )
            if body.localName == "semantics" and body.namespaceURI == MATHML_NS:
                # the content of an annotated math, its first element
                content = next(iter(elements(body)), None)
                if content is None:
                    raise ValueError(
                        f"The initial assignment of '{target}' of the model has no "
                        f"math in its semantics."
                    )
                body = content
            otherwise.appendChild(body)
            # the declarations of namespaces of its math, e.g. of a prefix
            for index in range(old.attributes.length if old.attributes else 0):
                declared = old.attributes.item(index)
                if isinstance(declared, minidom.Attr) and declared.name.startswith(
                    "xmlns:"
                ):
                    root.setAttribute(declared.name, declared.value)
            assignment.removeChild(old)
        assignment.appendChild(root)
    return written.text()


def _document(sbml: str) -> libsbml.SBMLDocument:
    """Read an SBML document.

    Args:
        sbml: the SBML.

    Returns:
        The document.

    Raises:
        ValueError: for SBML without a model.
    """
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(sbml)
    if doc.getModel() is None:
        raise ValueError("The SBML of the model has no model.")
    return doc


def _tolerances(model: SBMLModel) -> dict[str, float]:
    """Get the absolute tolerance of every state as the engine core integrates it.

    Args:
        model: the warm model of the variant, with the settings of the
            simulator of its project.

    Returns:
        The tolerance of every state by its id, the tolerances of a request
        of the engine (`SBMLModel.request_settings`).
    """
    per_state = model.request_settings()["absolute_tolerance"]
    if not isinstance(per_state, Mapping):  # pragma: no cover
        raise TypeError("the tolerance of a request of the engine is per state")
    return {
        str(sid): float(tolerance)
        for sid, tolerance in zip(
            model.state_ids(), per_state["per_state"], strict=True
        )
    }


def _settings(entry: ModelEntry) -> dict[str, Any]:
    """Get the settings of the integrator of sbmlsim-core of a project.

    Args:
        entry: the model, whose project gives the settings of its simulator.

    Returns:
        The settings, `DEFAULT_SETTINGS` with the tolerances of the project
        and the settings of its integrator which sbmlsim-core takes by the
        same name; a setting it has not is logged and not carried.
    """
    simulator = entry.project.simulator
    settings = dict(DEFAULT_SETTINGS)
    if simulator.relative_tolerance is not None:
        settings["relative_tolerance"] = float(simulator.relative_tolerance)
    tolerance = simulator.absolute_tolerance
    if tolerance is not None:
        settings["absolute_tolerance"] = {
            "scalar": float(AbsoluteTolerance.of(tolerance).smallest())
        }
    for name, value in simulator.integrator.items():
        if name in _CORE_SETTINGS:
            settings[name] = bool(value) if name == "stiff" else value
        else:
            logger.warning(
                "The setting '%s' of the integrator of the model '%s' is no setting "
                "of sbmlsim-core and is not carried by the bundle.",
                name,
                entry.id,
            )
    return settings
