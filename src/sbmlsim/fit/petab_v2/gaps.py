"""What PEtab v2 does not express about an sbmlsim optimization problem.

PEtab describes a parameter estimation problem as tables: a model, the
conditions and experiments it is simulated under, the observables, the
measurements and the parameters. `sbmlsim` describes more than that, i.e., the
units of everything, what a fit does with a subset of the data and how the
residuals are weighted, and less of it in tables: a `SimulationExperiment` is
python and its data can be a function of other data.

This module is the catalogue of the differences. Every `Gap` says what
`sbmlsim` has, what PEtab v2 offers for it and what the layer does about it,
and `gaps_of_problem` reports the gaps a given problem actually runs into, so
that what a specific export loses is known before it is written.
"""

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import TYPE_CHECKING, Any, Literal

from rich.table import Table

from sbmlsim.fit.objects import EVALUATED_KINDS, MappingKind
from sbmlsim.fit.options import (
    DataAtChangeType,
    ObjectiveType,
    ResidualType,
    WeightingCurvesType,
    WeightingPointsType,
)
from sbmlsim.fit.petab_v2.likelihood import noise_model_of
from sbmlsim.fit.petab_v2.observables import experiment_observables, inexpressible
from sbmlsim.fit.petab_v2.symbols import split_selection

if TYPE_CHECKING:
    from sbmlsim.fit.optimization import OptimizationProblem

logger = logging.getLogger(__name__)

#: the layers of a network which behave differently in training mode
EVALUATION_MODE_LAYERS: frozenset[str] = frozenset(
    {
        "Dropout",
        "Dropout1d",
        "Dropout2d",
        "Dropout3d",
        "AlphaDropout",
        "FeatureAlphaDropout",
        "BatchNorm1d",
        "BatchNorm2d",
        "BatchNorm3d",
        "InstanceNorm1d",
        "InstanceNorm2d",
        "InstanceNorm3d",
    }
)


class GapKind(StrEnum):
    """What the layer does about a difference to PEtab v2."""

    EXTENSION = "extension"
    """PEtab has no place for it, the `sbmlsim` extension of the problem
    carries it, so the round trip through `sbmlsim` is exact. The extension is
    required, i.e. a tool which does not know it rejects the problem rather
    than reading it without the information; `required_extension=False` writes
    a problem for other tools."""

    LOSSY = "lossy"
    """The information is transformed and the round trip is not exact, i.e.,
    the problem which is read back is not the problem which was written."""

    UNSUPPORTED = "unsupported"
    """There is no representation which keeps the meaning of the fit: the
    export raises, or, for a gap of a fit mapping (`MAPPING_GAPS`) and with
    `unsupported="skip"`, leaves the mappings out and names them in the
    extension and in the README of the problem."""


@dataclass(frozen=True)
class Gap:
    """A difference between an `sbmlsim` fit and a PEtab v2 problem.

    Attributes:
        id: identifier of the gap.
        kind: what the layer does about it.
        sbmlsim: what `sbmlsim` has.
        petab: what PEtab v2 offers for it, `-` if it offers nothing.
        detail: what the layer does and what it costs.
    """

    id: str
    kind: GapKind
    sbmlsim: str
    petab: str
    detail: str


#: every difference between an `sbmlsim` fit and a PEtab v2 problem
GAPS: tuple[Gap, ...] = (
    Gap(
        id="uncertain-value",
        kind=GapKind.LOSSY,
        sbmlsim="a value of a change is uncertain, an `sbmlsim.uncertainty."
        "Uncertain`: a nominal value with its distribution",
        petab="a condition assigns a value or a formula",
        detail="the nominal value is written, which is the value a fit "
        "simulates; the distribution is not part of the problem",
    ),
    Gap(
        id="units",
        kind=GapKind.EXTENSION,
        sbmlsim="pint units on the parameters, the observables and the data",
        petab="-",
        detail="the data is converted to the units of the model, which is what "
        "the objective uses, and the units are written to the extension. A tool "
        "which reads the problem without the extension gets the numbers in model "
        "units, which is what PEtab assumes anyway",
    ),
    Gap(
        id="mapping-kind",
        kind=GapKind.EXTENSION,
        sbmlsim="a fit mapping is training data, validation data, an outlier "
        "or excluded because the model does not describe it",
        petab="every measurement of a problem enters the objective",
        detail="everything a fit evaluates is written, i.e. the training data, "
        "the validation data and the outliers, and the kind of every mapping "
        "goes to the extension, so a round trip keeps the fit. A tool which "
        "reads the problem without the extension fits the validation data and "
        "the outliers as well, which is why the extension is required. The data "
        "the model does not describe is not part of the problem at all",
    ),
    Gap(
        id="fit-settings",
        kind=GapKind.EXTENSION,
        sbmlsim="`FitSettings`, i.e. the residual type, the parameter scale the "
        "optimizer searches in, the loss function, the weighting of curves and "
        "points and the tolerances of the integrator",
        petab="`noiseDistribution` per observable, the objective is the negative "
        "log likelihood. The `parameterScale` column of v1 is gone in v2, which "
        "says the scale is a property of the optimization and not of the problem",
        detail="the settings go to the extension, which is required because of "
        "them: a tool which reads the problem without the settings optimizes a "
        "different objective on the same data. The bounds and the start values "
        "are written on the linear scale, i.e. in the units of the model, which "
        "is what they are in `sbmlsim` as well",
    ),
    Gap(
        id="weights",
        kind=GapKind.LOSSY,
        sbmlsim="a weight per curve and a weight per point, `ERROR_WEIGHTING` "
        "weights a point with `|y/sd|`, i.e. the inverse coefficient of "
        "variation, and a count which differs per row weights a point with the "
        "count of its row (`count_weighting`)",
        petab="`noiseParameters` per measurement, i.e. the standard deviation",
        detail="the standard deviation of the data is written as the noise "
        "parameter, which is the closest PEtab has. The weights of `sbmlsim` are "
        "not a standard deviation, so the objective of a tool which reads the "
        "problem differs from the objective of the fit; the weights themselves "
        "are in the extension, the count of every measurement of a mapping "
        "weighted by the counts of its rows included",
    ),
    Gap(
        id="residual-baseline",
        kind=GapKind.EXTENSION,
        sbmlsim="`ABSOLUTE_TO_BASELINE` and `NORMALIZED_TO_BASELINE` subtract the "
        "first point of a curve from the data and from the prediction",
        petab="a measurement is the value of the observable",
        detail="the measurements are written as they are, i.e. not shifted to the "
        "baseline, and the residual type goes to the extension. `sbmlsim` "
        "subtracts the baseline again when it reads the problem",
    ),
    Gap(
        id="output-times",
        kind=GapKind.LOSSY,
        sbmlsim="the output of a `Simulation`, i.e. the steps of the integrator, "
        "exact `times` or a grid of `steps`",
        petab="the simulation is evaluated at the times of the measurements",
        detail="the grid goes to the extension so that `sbmlsim` simulates as "
        "before; another tool simulates the measurement times, which is the same "
        "fit with fewer output points",
    ),
    Gap(
        id="measurement-at-change",
        kind=GapKind.EXTENSION,
        sbmlsim="a data point at the time of a change after the start is compared "
        "with the state before the change (`FitSettings.data_at_change`, `before` "
        "by default), e.g. cumulative urine at the end of a collection which a "
        "change empties, except the points at the start of a curve with data at a "
        "later time (`FitMapping.start`, else the smallest time of its data "
        "before the rows an error model leaves out), the start of a collection",
        petab="a measurement at the time of a change of the condition is the value "
        "after the change",
        detail="the setting goes to the extension, so `sbmlsim` compares these "
        "measurements as before when it reads the problem, while another tool "
        "compares them with the state after the change. The export logs the "
        "measurements which take the state before a change; a fit with "
        "`data_at_change='after'` or whose data at a change are all first "
        "points of their curves has no such gap",
    ),
    Gap(
        id="condition-target",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="a change of a simulation names what it sets with a selection, "
        "i.e. `[S1]` is the concentration and `S1` the amount of a species",
        petab="a condition assigns an identifier, and what it means is what the "
        "model means: the amount of a species with `hasOnlySubstanceUnits=true` "
        "and the concentration of one with `false`",
        detail="a change which sets the concentration of an amount based species, "
        "or the amount of a concentration based one, is not an identifier PEtab "
        "can assign and the export raises. An observable is a math expression, so "
        "there the same case is written as `S1 / compartment`",
    ),
    Gap(
        id="data-functions",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="`Data` with a `function`, i.e. reference data or an observable "
        "which is calculated from other data by a python function",
        petab="an observable is a formula over the entities of the model",
        detail="a python function is not a formula, the export raises for an "
        "observable which is one. Reference data which is a function is written "
        "as the numbers it produces",
    ),
    Gap(
        id="noise-parameters",
        kind=GapKind.LOSSY,
        sbmlsim="a fit of weighted least squares (`ObjectiveType.LEAST_SQUARES`, "
        "the default of a fit defined in python) estimates the parameters of a "
        "model and weights the data of a curve, i.e. the spread of the data is "
        "data and not a parameter",
        petab="the parameters of the noise and of the observables are estimated "
        "with the parameters of the model, e.g. a `sd_<observable>` which the "
        "objective fits",
        detail="a parameter of a problem which is not an entity of a model is a "
        "parameter of the model the fit simulates, and an estimated one is a "
        "parameter of the fit. The weighted least squares does not depend on a "
        "parameter of the noise, so it keeps its start value. A fit with "
        "`ObjectiveType.LIKELIHOOD` or `POSTERIOR`, the default of a problem "
        "read without the extension, estimates it as PEtab does and has no "
        "such gap",
    ),
    Gap(
        id="noise-model",
        kind=GapKind.LOSSY,
        sbmlsim="the cost of a fit of weighted least squares "
        "(`ObjectiveType.LEAST_SQUARES`) is a weighted sum of squares. The noise "
        "formula and the noise distribution of a fit mapping are kept as its "
        "`NoiseModel`, which `log_likelihood` evaluates and this optimizer does "
        "not use",
        petab="`noiseFormula` and `noiseDistribution` per observable are the "
        "objective, i.e. the negative log likelihood of the measurements",
        detail="the noise model of a problem which is read is written as it "
        "was read, so the tables of a round trip agree. A fit with "
        "`ObjectiveType.LIKELIHOOD` or `POSTERIOR` minimizes the negative "
        "log-likelihood of the noise models and has no such gap. A fit mapping "
        "without a noise model is written with a normal noise of the standard "
        "deviation of its data, or of the mean of the absolute values of data "
        "without errors, and has "
        "that noise model when it is read back",
    ),
    Gap(
        id="sciml-model-format",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="a network is the NN YAML of PEtab SciML, which "
        "`sbmlsim.sciml` evaluates and compiles",
        petab="PEtab SciML also allows the formats `pytorch`, `equinox` and "
        "`lux.jl`, i.e. a network in the code of a framework",
        detail="the reader raises for a network which is not in the format "
        "`YAML` and names the network: the code of a framework is not read",
    ),
    Gap(
        id="sciml-layer-sbml",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="a network in the right hand side or in an observable is "
        "compiled into the model as assignment rules, which the MathML of "
        "SBML expresses",
        petab="a layer of the NN YAML is any layer of PEtab SciML, and a "
        "network of any layers sits in the right hand side",
        detail="a convolution, a pooling or a normalization layer, and `gelu` "
        "with the error function, have no MathML: the reader raises for such a "
        "network in the right hand side or in an observable and names the "
        "network and the node. Such a network runs before the simulation",
    ),
    Gap(
        id="sciml-training-mode",
        kind=GapKind.LOSSY,
        sbmlsim="a network is evaluated in evaluation mode: dropout is the "
        "identity and the normalization layers use their stored statistics",
        petab="PEtab SciML does not say in which mode a network is evaluated, "
        "the reference values of its test suite are built in training mode "
        "for dropout",
        detail="the values of a problem with such a layer differ from the ones "
        "of a tool which evaluates in training mode",
    ),
    Gap(
        id="sciml-priors",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="the objective of a fit has no priors (issue #190)",
        petab="`priorDistribution` and `priorParameters` of a parameter of a "
        "network, i.e. of all elements a row covers",
        detail="the reader raises for a prior on the parameters of a network "
        "and names the parameter. A problem with priors states a log-posterior, "
        "which the log-likelihood is not",
    ),
    Gap(
        id="priors",
        kind=GapKind.LOSSY,
        sbmlsim="the objective of a fit of weighted least squares or of the "
        "likelihood has no priors on the parameters",
        petab="`priorDistribution` and `priorParameters` of a parameter of "
        "the parameter table",
        detail="the prior of a parameter of the fit is its `FitParameter.prior` "
        "and is written as it was read; `log_prior` and `unnorm_log_posterior` "
        "evaluate it truncated at the bounds. A fit with "
        "`ObjectiveType.POSTERIOR` minimizes the negative log posterior with the "
        "priors and has no such gap. A prior on the parameters of a network is "
        "the gap `sciml-priors`, which raises",
    ),
    Gap(
        id="prior-correlation",
        kind=GapKind.EXTENSION,
        sbmlsim="the correlation of the normal scores of the priors of "
        "parameters, `OptimizationProblem.prior_correlation`, see "
        "`sbmlsim.fit.priors`",
        petab="PEtab v2 has independent priors only",
        detail="the parameter table has the prior of every parameter, the "
        "extension the correlation; a tool which reads the tables alone "
        "evaluates the priors as independent",
    ),
    Gap(
        id="draw-seed",
        kind=GapKind.EXTENSION,
        sbmlsim="the seed of the draws of distrib in the initial assignments "
        "of the models, `OptimizationProblem.draw_seed`: the simulation `i` "
        "of the fit draws from `child_seed(draw_seed, i)` of sbmlsim-core",
        petab="PEtab v2 has no seed",
        detail="the extension carries the seed, which `sbmlsim` reads back "
        "and gives sbmlsim-core as the seed of the problem, whose experiment "
        "`i` draws from `child_seed(draw_seed, i)`; a tool which reads the "
        "tables alone has no seed and cannot simulate the model",
    ),
    Gap(
        id="draw-order",
        kind=GapKind.LOSSY,
        sbmlsim="the simulation `i` of a fit of a model with draws draws from "
        "`child_seed(draw_seed, i)`, the index of the simulation among every "
        "simulation of the fit",
        petab="the experiment `i` of the problem, in the order the "
        "measurements name them, draws from `child_seed(draw_seed, i)`",
        detail="the experiments of the problem are not the simulations of the "
        "fit in their order, e.g. a training problem without the simulations "
        "of the validation data, a simulation of several kinds written as "
        "several experiments or a left out mapping, so an experiment draws "
        "other values than its simulation in the fit",
    ),
    Gap(
        id="parameter-scale",
        kind=GapKind.EXTENSION,
        sbmlsim="`FitParameter.scale`, the space the optimizer searches one "
        "parameter in: the elements of a network are negative and zero, and a "
        "parameter which a problem estimates as its logarithm, `log10_k`, has "
        "bounds which are not positive; both are searched on the linear scale",
        petab="PEtab v2 has no scale of a parameter. The problems of PEtab "
        "SciML carry the column `parameterScale` of PEtab v1",
        detail="the reader reads the column of a problem of PEtab SciML, the "
        "elements of a network are on the linear scale, as is a parameter "
        "whose lower bound is not positive, and the scale of a parameter goes "
        "to the extension",
    ),
    Gap(
        id="sciml-partial-array",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="every element of a network is its own `FitParameter`, so a "
        "fit can estimate some elements of an array or bound them differently",
        petab="a row of the parameter table of PEtab SciML describes the "
        "network, a layer or an array as a whole",
        detail="the export raises for an array whose elements differ in "
        "whether they are estimated or in their bounds and names the array. "
        "`network_fit_parameters` and `Hybridization.fit_parameters` describe "
        "the elements per network, layer and array, which is what PEtab "
        "expresses",
    ),
    Gap(
        id="sciml-input-formula",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="an input of a network before the simulation or with a formula "
        "per condition is a formula of any constant of the simulation, e.g. a "
        "compartment",
        petab="a condition and an input of a network before the simulation use "
        "only the parameters of the parameter table",
        detail="the export writes a parameter of the model which the fit does "
        "not estimate as a row of the parameter table which is not estimated, "
        "and raises for any other entity of the model and names the network, "
        "the input and the entity",
    ),
    Gap(
        id="foreign-extension",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="the reader interprets the `sbmlsim` extension of a problem",
        petab="a problem carries the extensions of any tool, and `required` "
        "says whether it can be interpreted without one of them",
        detail="a problem which requires an extension `sbmlsim` does not know "
        "is not read, the reader raises and names the extension. An extension "
        "which is not required is ignored with a message in the log",
    ),
    Gap(
        id="x-observable",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="the x of a fit mapping is any observable of the task",
        petab="a measurement is a value at a time",
        detail="a mapping whose x is not the time of the simulation, e.g. a dose "
        "response over a concentration, has no PEtab representation: the export "
        "raises, or leaves the mapping out with `unsupported='skip'`",
    ),
    Gap(
        id="scalar-observable",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="a fit mapping compares a value per simulation or values over a "
        "dimension of a scan with data",
        petab="a measurement is a value of an observable at a time of a condition",
        detail="the export raises for such a mapping, e.g. a PK parameter of a "
        "simulation, or leaves it out with `unsupported='skip'`",
    ),
    Gap(
        id="scan-task",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="the task of a fit mapping is a scan",
        petab="a condition sets fixed values, an experiment has no dimensions",
        detail="the export raises for such a mapping, or leaves it out with "
        "`unsupported='skip'`",
    ),
    Gap(
        id="experiment-observable",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="the y of a fit mapping is an observable of its experiment: a "
        "formula of selections and observables with reductions over the time "
        "(`max`, `min`, `mean`, `at`), a parameter of a PK observable or a "
        "python function (`Custom`)",
        petab="an observable is a formula of the entities of the model at a time",
        detail="a formula of selections and of other such formulas is written as "
        "its formula in the unit it declares. A timecourse which reads a "
        "reduction, a `PK` or a `Custom` observable has no formula: the export "
        "raises, or leaves the mapping out with `unsupported='skip'`. A value "
        "per simulation, e.g. of a `PK` observable, is the gap "
        "`scalar-observable`, and a `Data` with a python function the gap "
        "`data-functions`",
    ),
    Gap(
        id="condition-parameter",
        kind=GapKind.UNSUPPORTED,
        sbmlsim="a simulation sets any parameter of its model before its start "
        "or at a change, also a parameter the fit estimates, one of a noise "
        "formula or one which a network makes a row of the parameter table",
        petab="an id is a row of the parameter table or the target of a "
        "condition, not both",
        detail="the export raises for a mapping whose simulation sets a "
        "parameter of the fit, of a noise formula or of the networks and names "
        "the parameters, "
        "or leaves the mapping out with `unsupported='skip'`: the condition "
        "would replace the value the parameter table gives the parameter",
    ),
    Gap(
        id="selections",
        kind=GapKind.LOSSY,
        sbmlsim="a fit is a set of `SimulationExperiment` classes, and the "
        "selections of a task are the observables of its experiment",
        petab="a problem is one set of tables, the experiment a measurement "
        "belongs to is not part of it",
        detail="the reader builds one simulation experiment for the problem, so "
        "a task selects the observables of the whole problem and not those of "
        "the experiment it came from",
    ),
    Gap(
        id="integrator",
        kind=GapKind.EXTENSION,
        sbmlsim="the integrator settings of a model, i.e. "
        "`SBMLModel.set_integrator_settings`",
        petab="-",
        detail="the settings go to the extension",
    ),
    Gap(
        id="metadata",
        kind=GapKind.EXTENSION,
        sbmlsim="`MappingMetaData`, which describes what a curve is",
        petab="-",
        detail="the metadata goes to the extension",
    ),
    Gap(
        id="experiment-split",
        kind=GapKind.LOSSY,
        sbmlsim="one simulation whose fit mappings are training, validation "
        "and outlier data at once, e.g. an outlier curve simulated together "
        "with the curve which is fitted",
        petab="a `FitMappingCollection` is one kind, and "
        "`select_mapping_collections` gives an experiment one collection per "
        "kind it holds",
        detail="a simulation whose mappings span more than one kind is "
        "written as several PEtab experiments, one per kind, which all carry "
        "the same conditions, so the binding of a versioned parameter is "
        "unaffected: every one of them gets the same version. A problem "
        "which is read back therefore has more simulation groups than the "
        "fit which was written, so a coverage count or a group count read "
        "off it is higher than before, even though the simulations "
        "themselves and their result are the same",
    ),
)

#: the gaps by their id
GAPS_BY_ID: dict[str, Gap] = {gap.id: gap for gap in GAPS}

#: the unsupported gaps of a single fit mapping, which an export with
#: `unsupported="skip"` leaves out instead of raising: a mapping whose x is
#: not the time, a value per simulation or over a dimension of a scan, a task
#: which is a scan, a timecourse of an observable of the experiment which
#: reduces over the time and a simulation which sets a row of the parameter
#: table.
#: The other unsupported gaps are of the problem, e.g. a change which PEtab
#: cannot assign, and raise whatever the mode
MAPPING_GAPS: tuple[str, ...] = (
    "x-observable",
    "scalar-observable",
    "scan-task",
    "experiment-observable",
    "condition-parameter",
)

#: what an export does about a fit mapping of an unsupported gap: `raise`
#: refuses the problem, `skip` writes the other mappings and names it
UnsupportedMode = Literal["raise", "skip"]

#: the modes of `UnsupportedMode`
UNSUPPORTED_MODES: tuple[str, ...] = ("raise", "skip")


def _has_a_simulation_of_several_kinds(
    problem: OptimizationProblem, exported: Sequence[int]
) -> bool:
    """Check whether an exported simulation mixes the kinds of its mappings.

    `PetabExporter` writes one PEtab experiment per collection, and
    `helpers.select_mapping_collections` gives an experiment one collection
    per kind it holds; a simulation whose mappings are of several kinds is
    therefore written as several PEtab experiments which share one
    simulation, see the `experiment-split` gap.

    Args:
        problem: the initialized problem which is exported.
        exported: the indices of the mappings which are exported.

    Returns:
        `True` if a simulation of an exported mapping is shared by exported
        mappings of more than one of the kinds
        `sbmlsim.fit.objects.EVALUATED_KINDS`, `False` otherwise.
    """
    groups: dict[tuple[int, int], set[MappingKind]] = {}
    for k in exported:
        kind = problem.mapping_kinds[k]
        if kind not in EVALUATED_KINDS:
            # not written by the exporter, see `PetabExporter.indices`
            continue
        key = (id(problem.models[k]), id(problem.simulations[k]))
        groups.setdefault(key, set()).add(kind)
    return any(len(kinds) > 1 for kinds in groups.values())


def draws_in_order(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> bool:
    """Check whether the experiments of an export draw what the fit draws.

    The simulation `i` of a fit (`OptimizationProblem.mapping_groups`) draws
    the draws of distrib of its model from `child_seed(draw_seed, i)`, and
    sbmlsim-core gives the experiment `i` of a PEtab problem, in the order the
    measurements name them, `child_seed(draw_seed, i)`. `PetabExporter`
    writes one experiment per collection, model and simulation and the
    measurements in the order of the mappings, so the two draw the same only
    if these experiments are the first simulations of the fit, every one once
    and in their order.

    Args:
        problem: the initialized problem which is exported.
        indices: the indices of the mappings which are exported, in their
            order; every mapping if `None`.

    Returns:
        `True` if the experiment `i` of the export is the simulation `i` of
        the fit for every `i`, `False` otherwise.
    """
    group_of = {k: g for g, group in enumerate(problem.mapping_groups) for k in group}
    experiments: dict[tuple[int, int, int], int] = {}
    for k in _exported(problem, indices):
        key = (
            problem.collection_indices[k],
            id(problem.models[k]),
            id(problem.simulations[k]),
        )
        experiments.setdefault(key, group_of[k])
    return list(experiments.values()) == list(range(len(experiments)))


def _exported(
    problem: OptimizationProblem, indices: Sequence[int] | None
) -> Sequence[int]:
    """Get the indices of the exported mappings, every mapping by default."""
    return range(len(problem.mapping_keys)) if indices is None else indices


def unsupported_mappings(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> dict[str, list[int]]:
    """Get the fit mappings of the unsupported gaps of a single mapping.

    The gaps are the ones of `MAPPING_GAPS`: a timecourse whose x is not the
    time (`x-observable`), a value per simulation or values over a dimension
    of a scan (`scalar-observable`), a task which is a scan (`scan-task`), a
    timecourse of an observable of the experiment which has no formula of
    PEtab (`experiment-observable`, see
    `sbmlsim.fit.petab_v2.observables.inexpressible`) and a simulation which
    sets a parameter of the parameter table (`condition-parameter`, see
    `condition_parameters`). A mapping can hit several of them.

    Args:
        problem: the initialized problem which is exported.
        indices: the indices of the mappings which are exported, e.g. those of
            the kinds of `PetabExporter.kinds`; every mapping if `None`.

    Returns:
        Gap id -> the indices of the mappings which hit it, in the order of
        the problem; a gap without a mapping is not a key, the keys are in
        the order of `MAPPING_GAPS`.
    """
    found = _observation_gaps(problem, indices)
    conflicts = condition_parameters(problem, indices)
    if conflicts:
        found["condition-parameter"] = list(conflicts)
    return {gap: found[gap] for gap in MAPPING_GAPS if gap in found}


def _observation_gaps(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> dict[str, list[int]]:
    """Get the mappings of the gaps of `MAPPING_GAPS` of their observation alone.

    These are the gaps of a mapping which do not depend on the other
    mappings, all but `condition-parameter`, see `unsupported_mappings`.
    """
    found: dict[str, list[int]] = {}
    for k in _exported(problem, indices):
        kind = problem.observation_kinds[k]
        if kind == "timecourse" and problem.xid_observable[k] != "time":
            found.setdefault("x-observable", []).append(k)
        if kind != "timecourse":
            found.setdefault("scalar-observable", []).append(k)
        if problem.scans[k] is not None:
            found.setdefault("scan-task", []).append(k)
        if kind == "timecourse" and inexpressible(experiment_observables(problem, k)):
            found.setdefault("experiment-observable", []).append(k)
    return found


def condition_parameters(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> dict[int, list[str]]:
    """Get the parameters of the parameter table the simulation of a mapping sets.

    The parameter table of an export has the parameters of the fit, the
    parameters of the noise formulas of the exported mappings and the rows
    of the networks of a problem with hybridizations
    (`sbmlsim.fit.petab_v2.sciml_export.table_rows`), and the changes of a
    simulation are the conditions of its experiment, see
    `PetabExporter._periods`. PEtab does not allow an id in both tables, so a
    mapping whose simulation sets such a parameter has no PEtab
    representation (`condition-parameter`).

    Args:
        problem: the initialized problem which is exported.
        indices: the indices of the mappings which are exported; every
            mapping if `None`. The noise of a mapping with another gap of
            `MAPPING_GAPS` adds no rows, the export leaves it out.

    Returns:
        The index of every mapping whose simulation sets such a parameter ->
        the ids of these parameters, sorted, in the order of the problem.
    """
    exported = _exported(problem, indices)
    rows = {parameter.pid for parameter in problem.parameters}
    if problem.hybridizations:
        # the import needs the extra `sciml-authoring`, as the export of the networks
        from sbmlsim.fit.petab_v2.sciml_export import table_rows

        rows |= table_rows(problem)
    # the parameters of the noise of a mapping which another gap leaves out
    # are no rows of the table
    left_out = {k for ks in _observation_gaps(problem, exported).values() for k in ks}
    for k in (k for k in exported if k not in left_out):
        rows.update(
            parameter.pid for parameter in noise_model_of(problem, k).parameters
        )
    groups = {k: g for g, group in enumerate(problem.mapping_groups) for k in group}
    found: dict[int, list[str]] = {}
    for k in exported:
        plan = problem.plans[groups[k]]
        assignments = [
            *plan.preinit,
            *(a for event in plan.events for a in event.assignments),
            *(plan.steady_state.preinit if plan.steady_state is not None else ()),
        ]
        targets = {split_selection(a.target)[0] for a in assignments} & rows
        if targets:
            found[k] = sorted(targets)
    return found


def mapping_name(problem: OptimizationProblem, k: int) -> str:
    """Get the name of a fit mapping in a message, `<experiment>.<mapping>`."""
    return f"{problem.experiment_keys[k]}.{problem.mapping_keys[k]}"


def gap_mappings(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> dict[str, list[str]]:
    """Get the fit mappings which hit the unsupported gaps of a single mapping.

    Args:
        problem: the initialized problem which is exported.
        indices: the indices of the mappings which are exported, e.g. those of
            the kinds of `PetabExporter.kinds`; every mapping if `None`.

    Returns:
        Gap id (one of `MAPPING_GAPS`, see `unsupported_mappings`) -> the
        mappings which hit it as
        `<experiment>.<mapping>`, in the order of the problem; a gap without a
        mapping is not a key.
    """
    return {
        gap: [mapping_name(problem, k) for k in ks]
        for gap, ks in unsupported_mappings(problem, indices).items()
    }


def gaps_of_problem(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> list[Gap]:
    """Report the gaps an optimization problem runs into.

    The problem must be initialized, i.e., its mappings are resolved; the gaps
    of the data are only known then.

    Args:
        problem: the problem which is exported.
        indices: the indices of the mappings which are exported, e.g. those of
            the kinds of `PetabExporter.kinds`, whose kinds, observables and
            tasks decide the gaps of the mappings; every mapping if `None`.

    Returns:
        The gaps which apply to this problem, in the order of `GAPS`.

    Raises:
        ValueError: if the problem is not initialized.
    """
    if not problem.is_initialized:
        raise ValueError(
            f"'{problem.opid}': the gaps of a problem require the resolved "
            f"mappings, call `initialize(settings)` first."
        )

    hits: set[str] = {"units", "fit-settings", "output-times"}
    exported = _exported(problem, indices)
    if len({problem.experiment_keys[k] for k in exported}) > 1:
        hits.add("selections")
    if len({problem.mapping_kinds[k] for k in exported}) > 1:
        hits.add("mapping-kind")
    if _has_a_simulation_of_several_kinds(problem, exported):
        hits.add("experiment-split")
    if problem.residual in {
        ResidualType.ABSOLUTE_TO_BASELINE,
        ResidualType.NORMALIZED_TO_BASELINE,
    }:
        hits.add("residual-baseline")
    if problem.weighting_points != WeightingPointsType.NO_WEIGHTING or set(
        problem.weighting_curves
    ) - {WeightingCurvesType.POINTS}:
        hits.add("weights")

    fitted = {p.pid for p in problem.parameters} | {
        p.target_id for p in problem.parameters
    }
    objective = problem.settings_initialized.objective
    likelihood = objective is not ObjectiveType.LEAST_SQUARES
    for k in exported:
        noise = problem.noise_models[k]
        if noise is None or likelihood:
            continue
        hits.add("noise-model")
        if any(parameter.estimate for parameter in noise.parameters):
            hits.add("noise-parameters")
        try:
            symbols = set(noise.symbols)
        except ValueError:
            # a noise formula which is not math, the log-likelihood reports it
            symbols = set()
        if symbols & fitted:
            hits.add("noise-parameters")

    if objective is not ObjectiveType.POSTERIOR and any(
        parameter.prior is not None for parameter in problem.parameters
    ):
        hits.add("priors")
    if problem.prior_correlation is not None:
        hits.add("prior-correlation")
    if problem.draw_seed is not None and any(problem.models[k].draws for k in exported):
        hits.add("draw-seed")
        if not draws_in_order(problem, exported):
            hits.add("draw-order")
    if any(parameter.scale is not None for parameter in problem.parameters):
        hits.add("parameter-scale")
    for hybridization in problem.hybridizations:
        # the layers of a network of `sbmlsim.sciml`, without importing it
        model = getattr(getattr(hybridization, "network", None), "model", None)
        layer_types = {layer.layer_type for layer in getattr(model, "layers", [])}
        if layer_types & EVALUATION_MODE_LAYERS:
            hits.add("sciml-training-mode")

    # the x of a timecourse only: a value per simulation has no x and a
    # dimension mapping has the dimension as its x, both are scalar observables
    for k in exported:
        xid = problem.xid_observable[k]
        if problem.observation_kinds[k] == "timecourse" and xid != "time":
            logger.warning(
                "'%s': the x of the mapping '%s' is '%s' and not the time of the "
                "simulation, which PEtab cannot express.",
                problem.opid,
                problem.mapping_keys[k],
                xid,
            )
            hits.add("x-observable")
    hits.update(gap_mappings(problem, exported))
    at_changes = measurements_at_changes(problem, exported)
    if at_changes:
        logger.warning(
            "'%s': the measurements %s are at the time of a change after the "
            "start of their simulation and are compared with the state before "
            "the change, a tool which does not read the extension compares them "
            "with the state after it.",
            problem.opid,
            "; ".join(f"{name} at {times}" for name, times in at_changes.items()),
        )
        hits.add("measurement-at-change")

    if any(problem.simulations[k].uncertain_values() for k in exported):
        hits.add("uncertain-value")
    return [gap for gap in GAPS if gap.id in hits]


def measurements_at_changes(
    problem: OptimizationProblem, indices: Sequence[int] | None = None
) -> dict[str, list[float]]:
    """Get the measurements a fit compares with the state before a change.

    A measurement at the time of a change after the start takes the state
    before the change, except the points at the start of its curve
    (`FitMapping.start`, else the smallest time of its data before the rows an
    error model leaves out), see `sbmlsim.fit.options.FitSettings.data_at_change`.

    Args:
        problem: the initialized problem which is exported.
        indices: the indices of the mappings which are exported; every
            mapping if `None`.

    Returns:
        `<experiment>.<mapping>` -> the times of its measurements which take
        the state before a change, in the order of the problem; empty for a
        fit which compares the data with the state after a change.
    """
    settings = problem.settings_initialized
    if settings.data_at_change is not DataAtChangeType.BEFORE:
        return {}
    found: dict[str, list[float]] = {}
    for k in _exported(problem, indices):
        times = problem.times_before_changes(k)
        if times.size:
            found[mapping_name(problem, k)] = [float(t) for t in times]
    return found


def gaps_table(gaps: Iterable[Gap], title: str | None = None) -> Table:
    """Get the table of the gaps for the console.

    Args:
        gaps: gaps to show.
        title: title of the table.

    Returns:
        The table of the gaps with their kind and what the layer does.
    """
    table = Table(title=title, title_justify="left", header_style="bold")
    table.add_column("gap")
    table.add_column("kind")
    table.add_column("sbmlsim")
    table.add_column("PEtab v2")
    style: dict[GapKind, str] = {
        GapKind.EXTENSION: "green",
        GapKind.LOSSY: "orange3",
        GapKind.UNSUPPORTED: "red",
    }
    for gap in gaps:
        table.add_row(
            gap.id,
            f"[{style[gap.kind]}]{gap.kind.value}[/{style[gap.kind]}]",
            gap.sbmlsim,
            gap.petab,
        )
    return table


def gaps_dict(gaps: Iterable[Gap]) -> list[dict[str, Any]]:
    """Get the gaps as dictionaries, i.e., for a report or the extension."""
    return [
        {
            "id": gap.id,
            "kind": gap.kind.value,
            "sbmlsim": gap.sbmlsim,
            "petab": gap.petab,
            "detail": gap.detail,
        }
        for gap in gaps
    ]
