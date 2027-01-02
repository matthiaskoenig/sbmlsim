"""The kinds of a fit: the fit, its profiles, Fisher information, report, PEtab.

Every spec names a fit problem of a project, `project` (`module:attribute` of
a `sbmlsim.project.Project`) and `subset` (a key of `Project.fits`). The
kinds which start from a finished fit read its records from the input `fit`
(`--input fit=DIR`): the out of a `fit` run, whose records are in its
directory `<opid>`, or a records directory itself, i.e. a directory with the
`parameters.json` of the fit and the `optimization_result.json` of its
repeats next to it, e.g. the out of an `identifiability` or a `fisher` run,
which copy the records of their fit, so a report reads the analyses and the
fit from one directory.

- `fit` (`FitSpec`) optimizes the problem, one unit per block of repeats,
  `unit_blocks(repeats)`: `<opid>/runs/<opid>_run_<k>.json` are the repeats
  (the units and the checkpoints of a resume), the merge writes
  `<opid>/optimization_result.json`, `<opid>/parameters.json` (the best run)
  and `<opid>/fits.tsv`, with `identifiability` the profiles and the Fisher
  information of the best run, `<opid>/identifiability.json` and
  `<opid>/fisher.json`, with `posterior` the Laplace approximation of the
  posterior of the best run, `<opid>/posterior.json` (`sbmlsim.fit.posterior`),
  with `sample` (a `SampleSpec`) the samples of the posterior by Markov chain
  Monte Carlo from the best run, `<opid>/posterior_sample.json`
  (`sbmlsim.fit.sampling`), with the seed the plan sets,
  with `report` the report of the fit into `<opid>`,
  and with `adopt` the record of the fit, `fits/<opid>`, and `adopted.json`,
  the adopted fits of the project with the fit adopted for its subset (the
  files of the project are never written). Least squares starts from
  `start`, which the plan resolves into a point, instead of samples of the
  bounds, and with `record_adopted` the fit keeps the adopted fits of the
  other subsets fixed at the values of their records, which its problem
  simulates whatever its models hold, and records them, see
  `sbmlsim.fit.project_fits`; the plan refuses a fit whose bounds let a
  remainder `1 - a - b` of a model of the project become negative.
- `identifiability` (`IdentifiabilitySpec`) computes the profile likelihoods,
  one unit per parameter, `profiles/<pid>.json`, which the merge combines
  into `identifiability.json`, with `fisher` also `fisher.json`.
- `fisher` (`FisherSpec`) computes the Fisher information, `fisher.json`,
  with `posterior` also the Laplace approximation of the posterior,
  `posterior.json`, and with `sample` the samples of the posterior,
  `posterior_sample.json`.
- `report` (`ReportSpec`) writes the report of the records, `report/`, with
  `adopted` the report of the adopted fit of the subset, of every adopted fit
  for the subset `all`, from its record in the project into `<fit id>/`; a
  report has the context of the project (`sbmlsim.fit.cli.records_context`).
- `petab` (`PetabSpec`) writes the problem as PEtab v2 at the best parameters
  of a fit when one is given: the training problem, `petab/training/`, and
  the validation problem, `petab/validation/`, each a `problem.yaml` with its
  tables and its `README.md`; without `split` the one problem of every kind,
  `petab/problem.yaml`. The fit mappings PEtab cannot express, e.g. a PK
  parameter of a simulation, are left out and named (`unsupported`).
- `adopt` (`AdoptSpec`) adopts a finished fit of the input `fit`: its record
  into `fits/<fit id>` and `adopted.json`, as `fit` with `adopt` does.

Every record file is written atomically, so a unit computed again leaves
complete files. The modules of the fit are imported when a kind runs, not
when this module is imported.
"""

from __future__ import annotations

import json
import logging
import math
import shutil
from collections.abc import Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import TYPE_CHECKING, Any, ClassVar, Final, Literal, override

import numpy as np
from pydantic import Field, model_validator

from sbmlsim.atomic import atomic_path, write_text_atomic
from sbmlsim.cgroup import available_cpus
from sbmlsim.run.kinds import (
    ConfigurationError,
    Kind,
    PlanMismatch,
    Spec,
    SplitSpec,
    load_project_ref,
    planned,
    register,
)
from sbmlsim.run.units import MissingUnits, unit_blocks

if TYPE_CHECKING:
    from sbmlsim.fit.cli import FitDefinition, FitRecords
    from sbmlsim.fit.fisher import FisherInformation
    from sbmlsim.fit.identifiability import ProfileSettings
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.fit.options import FitSettings, SamplingType
    from sbmlsim.fit.parameters import ParameterSet
    from sbmlsim.fit.sampling import PosteriorSample
    from sbmlsim.run.context import RunContext

__all__ = [
    "ADOPT",
    "FISHER",
    "FIT",
    "IDENTIFIABILITY",
    "PETAB",
    "REPORT",
    "AdoptSpec",
    "FisherSpec",
    "FitProblemSpec",
    "FitSpec",
    "IdentifiabilitySpec",
    "PetabSpec",
    "ProfileSpec",
    "ReportSpec",
    "SampleSpec",
]

logger = logging.getLogger(__name__)

#: the result of the optimization of a fit, its repeats, settings and provenance
RESULT_FILE = "optimization_result.json"
#: the best parameter set of a fit
PARAMETERS_FILE = "parameters.json"
#: the repeats of a fit as a table
FITS_FILE = "fits.tsv"
#: the profiles of a fit
IDENTIFIABILITY_FILE = "identifiability.json"
#: the Fisher information of a fit
FISHER_FILE = "fisher.json"
#: the Laplace approximation of the posterior of a fit, `POSTERIOR_FILE` of
#: `sbmlsim.fit.posterior`
POSTERIOR_FILE = "posterior.json"
#: the samples of the posterior of a fit, `SAMPLE_FILE` of
#: `sbmlsim.fit.sampling`
SAMPLE_FILE = "posterior_sample.json"
#: the blocks of the settings of a sampler, the `options` of a `SampleSpec`
SAMPLE_OPTIONS: Final[tuple[str, ...]] = (
    "ensemble",
    "proposal",
    "tempering",
    "nuts",
    "zscore",
)
#: the records of a fit which an analysis of it copies into its out
FIT_RECORDS: tuple[str, ...] = (RESULT_FILE, PARAMETERS_FILE)
#: the directory of the profiles of the units of an identifiability analysis
PROFILES_DIR = "profiles"
#: the name of the report in the out of a report
REPORT_NAME = "report"
#: the directory of the PEtab problem in the out of a petab run
PETAB_DIR = "petab"
#: the directory of the records of the adopted fits in the out of a fit
FITS_DIR: Final = "fits"


# ----------------------------------------------------------------------------
# the specs
# ----------------------------------------------------------------------------
class FitProblemSpec(Spec):
    """The fit problem of a project which a spec of a fit kind names.

    Attributes:
        project: the project, `module:attribute`.
        subset: the fit problem, a key of the fits of the project.
    """

    project: str
    subset: str


class JacobianSpec(Spec):
    """The jacobian of the Fisher information of a kind which computes one.

    Attributes:
        require_sensitivities: require the forward sensitivities of sbmlsim-core as
            the jacobian (`sbmlsim.fit.fisher.fisher_information`), failing
            naming why the problem has none; without it the sensitivities are
            taken where the problem has them and the central differences of
            sbmlsim-core otherwise.
    """

    require_sensitivities: bool = False


class SampleSpec(Spec):
    """The settings of the sampling of the posterior of a fit, after the fit.

    The arguments of `sbmlsim.fit.sampling.posterior_sample`.

    Attributes:
        method: the sampler, one of `sbmlsim.fit.sampling.METHODS`.
        samples: the samples of every chain (of every walker of an ensemble)
            after its start.
        seed: the seed of the streams of the chains; the plan sets one given
            none (of a fit its seed), so every run of the plan and a resume
            sample the same chains.
        max_seconds: the seconds the sampling may take, after which it stops
            with the samples it has; no limit without.
        starts: the chains start at the best `starts` runs of the fit, one
            per chain of `adaptive_metropolis` and of `nuts`; at the best run
            alone by default.
        options: the blocks of the settings of the sampler of sbmlsim-core,
            `ensemble`, `proposal`, `tempering` and `nuts`, and `zscore`, the
            threshold of the Geweke test of the burn-in.
    """

    method: Literal[
        "ensemble",
        "adaptive_metropolis",
        "parallel_tempering",
        "adaptive_parallel_tempering",
        "nuts",
    ] = "ensemble"
    samples: int = Field(default=1000, ge=1)
    seed: int | None = None
    max_seconds: float | None = None
    starts: int = Field(default=1, ge=1)
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _check_options(self) -> SampleSpec:
        """Check that the options are blocks of the settings of a sampler.

        Raises:
            ValueError: for an option which is none of `SAMPLE_OPTIONS`.
        """
        unknown = sorted(set(self.options) - set(SAMPLE_OPTIONS))
        if unknown:
            raise ValueError(
                f"The options of a sampling are {', '.join(SAMPLE_OPTIONS)}, not "
                f"{unknown}; 'method', 'samples', 'seed', 'max_seconds' and "
                f"'starts' are fields of 'sample'."
            )
        return self


class ProfileSpec(Spec):
    """The settings of profile likelihoods, of an analysis or after a fit.

    Every setting of `sbmlsim.fit.identifiability.ProfileSettings` with its
    default, `optimizer` its `optimizer_kwargs`.

    Attributes:
        alpha: the confidence level of the intervals.
        degrees_of_freedom: the degrees of freedom of the threshold.
        initial_step: the first step of a scan in decades.
        min_step: the smallest step in decades.
        max_step: the largest step in decades.
        step_factor: the factor a step is reduced or enlarged by.
        max_cost_fraction: the largest increase of the cost a single step may
            cause, as a fraction of the distance between the minimal cost and
            the threshold.
        max_points: the largest number of points of a scan in one direction.
        flatness: a profile which rises by less than this fraction of the
            distance between the minimal cost and the threshold, on both
            sides, is flat.
        reoptimize: optimize the other parameters at every point.
        timeout: the seconds after which the analysis is given up, no limit
            without, so that a long run is bounded and writes what it has:
            the scans which have not begun when it passed, counted from the
            start of the scans, are given up, and their parameters have no
            profile and are named in the result (#522).
        optimizer: arguments of the least squares optimizer of the other
            parameters, `ProfileSettings.optimizer_kwargs`.
        pids: the parameters to profile, distinct parameters of the problem,
            the noise parameters `sigma_<role>__<group>` of the error models
            of a fit of the likelihood among them; the ones
            `profile_likelihood` profiles by default without, every parameter
            which is no element of a network (the plan of the kind
            `identifiability` sets them).
    """

    alpha: float = 0.95
    degrees_of_freedom: int = 1
    initial_step: float = 0.1
    min_step: float = 0.01
    max_step: float = 1.0
    step_factor: float = 2.0
    max_cost_fraction: float = 0.2
    max_points: int = 50
    flatness: float = 0.05
    reoptimize: bool = True
    timeout: float | None = None
    optimizer: dict[str, Any] = Field(default_factory=dict)
    pids: list[str] | None = None


class FitSpec(FitProblemSpec, SplitSpec, JacobianSpec):
    """The spec of a fit: the repeats of the optimization of a problem.

    Attributes:
        opid: the id of the fit, the directory of its records; the plan sets
            the subset without, with `adopt` the id of a fit.
        repeats: the number of optimization runs.
        algorithm: the optimizer, least squares `LSQ` or differential
            evolution `DE`.
        seed: the seed of the start values and the runs; the plan draws one
            without.
        studies: the studies of the problem to fit, all without.
        timeout: the seconds a single run may take, no limit without.
        optimizer: further arguments of the optimizer, see `run_fit`.
        start: the point least squares starts from instead of samples of the
            bounds: the values by parameter id, a JSON file of them, the
            directory of the records of a fit or the id of an adopted fit of
            the project, see `sbmlsim.fit.project_fits.start_point`; needs
            `LSQ` and one repeat. The plan resolves it into the values, so
            every unit and a resume start from the same point, and keeps the
            given start in `start_from`; a relative path of a spec file is
            relative to the file, a fit id stays a name.
        start_from: the name of the start as it was given, the fit id or the
            name of its directory or file (`start_name`), set by the plan,
            which the provenance of the fit records.
        record_adopted: keep the adopted fits of the other subsets of the
            project fixed at the values of their records, which the problem
            of the fit simulates whatever its models hold (a model which
            holds other values is named in a warning, its factory has not
            run since an adoption), and record them and these values in the
            provenance of the fit; its report names them. Without, the fit
            simulates the values of the models and records none.
        fixed_fits: the adopted fits of the other subsets, set by the plan with
            `record_adopted`, so every unit records the same ones.
        fixed_values: the values of their parameters which the fit does not
            fit, by parameter id in the units of the model, set by the plan
            with them; the problem of the fit simulates them.
        identifiability: compute the profile likelihoods of the parameters of
            the best run after the fit, `<opid>/identifiability.json`.
        profile: the settings of these profiles.
        fisher: compute the Fisher information with the profiles,
            `<opid>/fisher.json`.
        posterior: compute the Laplace approximation of the posterior of the
            best run, `<opid>/posterior.json`, from the Fisher information of
            the profiles when they have it.
        sample: sample the posterior by Markov chain Monte Carlo from the best
            run, `<opid>/posterior_sample.json`, which the report of the fit
            shows; its seed is the one of the fit given none.
        report: write the report of the fit into `<opid>`, with the context
            of the project; true by default with `adopt`, so that the record
            of an adopted fit has its report.
        mapping_figures: draw the figure of every fit mapping in the report.
        adopt: adopt the fit, which needs its `identifiability`: copy its
            record into `fits/<opid>` and write `adopted.json`, the adopted
            fits of the project with this fit for its subset.
    """

    path_strings: ClassVar[tuple[str, ...]] = ("start",)

    opid: str | None = None
    repeats: int = Field(default=4, ge=1)
    algorithm: Literal["LSQ", "DE"] = "LSQ"
    seed: int | None = None
    studies: list[str] | None = None
    timeout: float | None = None
    optimizer: dict[str, Any] = Field(default_factory=dict)
    start: dict[str, float] | str | None = None
    start_from: str | None = planned()
    record_adopted: bool = True
    fixed_fits: list[str] | None = planned()
    fixed_values: dict[str, float] | None = planned()
    identifiability: bool = False
    profile: ProfileSpec = Field(default_factory=ProfileSpec)
    fisher: bool = True
    posterior: bool = False
    sample: SampleSpec | None = None
    report: bool = False
    mapping_figures: bool = True
    adopt: bool = False

    @override
    @classmethod
    def is_name(cls, field: str, value: str) -> bool:
        """Check whether a start is the id of a fit, which is no path.

        Args:
            field: the name of the field, `start`.
            value: its string.

        Returns:
            Whether the string is one name of the form of the id of a fit,
            `<subset>_<date>_<time>__<hash>`, which the plan finds in the
            fits of the project.
        """
        from sbmlsim.fit.result import FIT_ID

        return (
            field == "start"
            and len(Path(value).parts) == 1
            and FIT_ID.match(value) is not None
        )

    @model_validator(mode="before")
    @classmethod
    def _report_of_an_adopted_fit(cls, data: Any) -> Any:
        """Report an adopted fit unless `report` is given."""
        if isinstance(data, dict) and data.get("adopt") and "report" not in data:
            return {**data, "report": True}
        return data


class AdoptSpec(Spec):
    """The spec of the adoption of a finished fit.

    Attributes:
        project: the project, `module:attribute`.
        fit: the records of the fit, the input `fit`: a records directory or
            the out of a fit run; the id of the fit, the id of its result,
            names its subset, `<subset>_<date>_<time>__<hash>`.
        force: adopt the fit although the project has adopted it already,
            i.e. replace its record.
    """

    project: str
    fit: Path | None = None
    force: bool = False


class IdentifiabilitySpec(FitProblemSpec, SplitSpec, ProfileSpec, JacobianSpec):
    """The spec of the profile likelihoods of the parameters of a fit.

    The settings of the profiles are the ones of `ProfileSpec`, and the
    jacobian of the Fisher information is the one of `JacobianSpec`.

    Attributes:
        fit: the records of the fit, the input `fit`.
        fisher: compute the Fisher information as well, `fisher.json`.
        studies: the studies of the fit, all without, as `FitSpec.studies`
            of a fit limited to studies: the plan resolves the noise
            parameters of the error models of the problem of these studies
            when it does not have the records of the fit, e.g. in a workflow
            which plans before the fit runs. With the records the plan, the
            units and the merge take the studies the fit recorded.
        noise_parameters: the noise parameters of the problem of the fit,
            `OptimizationProblem.noise_pids`, set by the plan; a unit and the
            merge refuse a stored fit which has others, e.g. of other studies
            or of other settings than the plan resolved them with.
    """

    fit: Path | None = None
    fisher: bool = True
    studies: list[str] | None = None
    noise_parameters: list[str] | None = planned()


class FisherSpec(FitProblemSpec, JacobianSpec):
    """The spec of the Fisher information of the parameters of a fit.

    Attributes:
        fit: the records of the fit, the input `fit`.
        step: the relative step of the finite differences, the default of
            `fisher_information` without; a given step takes the differences
            and not the sensitivities of the engine.
        posterior: compute the Laplace approximation of the posterior from the
            Fisher information as well, `posterior.json`.
        sample: sample the posterior by Markov chain Monte Carlo from the
            parameter set of the fit as well, `posterior_sample.json`; the
            plan draws its seed given none.
    """

    fit: Path | None = None
    step: float | None = None
    posterior: bool = False
    sample: SampleSpec | None = None


class ReportSpec(FitProblemSpec):
    """The spec of the report of the records of a fit.

    Attributes:
        subset: the fit problem; with `adopted` the subset whose adopted fit
            is reported, `all` (`sbmlsim.project.ALL_SUBSETS`) for every
            adopted fit.
        fit: the records, the input `fit`, e.g. the out of an
            identifiability analysis, whose profiles the report shows.
        adopted: report the adopted fits of the project from their records
            (`Project.adopted_record`) instead of the input `fit`, each into
            the directory of its fit id.
        mapping_figures: draw the figure of every fit mapping.
        group_by: the groupings of the report, the columns of one grouping
            per list; the groupings of the fit problem without.
    """

    fit: Path | None = None
    adopted: bool = False
    mapping_figures: bool = True
    group_by: list[list[str]] | None = None

    @model_validator(mode="after")
    def _check_adopted(self) -> ReportSpec:
        """Check that a report of the adopted fits has no input `fit`.

        Raises:
            ValueError: for a report of the adopted fits with an input `fit`.
        """
        if self.adopted and self.fit is not None:
            raise ValueError(
                "The report of the adopted fits reads their records in the "
                "project, not the input 'fit'."
            )
        return self


class PetabSpec(FitProblemSpec):
    """The spec of the PEtab v2 problem of a fit problem.

    Attributes:
        fit: the records of a fit, the problem starts from its best
            parameters; the start values of the problem without.
        required_extension: mark the extension `sbmlsim` as required.
        split: write the training and the validation problem of the fit,
            `petab/training` and `petab/validation`
            (`sbmlsim.fit.petab_v2.to_petab_problems`): the problem a tool
            fits and the problem it evaluates the fit with, the parameters
            fixed at the values of the fit. `False` writes the one problem of
            the training data, the validation data and the outliers,
            `petab/problem.yaml`, whose extension says the kind of every
            mapping, the exact round trip of the fit through `sbmlsim`.
        unsupported: what the export does about a fit mapping PEtab v2 cannot
            express (`sbmlsim.fit.petab_v2.gaps.MAPPING_GAPS`): `skip` (the
            default) writes the problem without it and names it in the
            extension and the README, `raise` fails the run. A run is the
            analysis of a project, whose fits often compare PK parameters or
            the points of a scan with data: the problem of the rest of the
            data is still the problem other tools can fit, and the README says
            what it lacks, whereas `to_petab` raises by default, so a caller of
            the library does not lose data without asking for it.
    """

    fit: Path | None = None
    required_extension: bool = True
    split: bool = True
    unsupported: Literal["raise", "skip"] = "skip"


# ----------------------------------------------------------------------------
# what the kinds share
# ----------------------------------------------------------------------------


def _definition(spec: FitProblemSpec, subset: str | None = None) -> FitDefinition:
    """Get the fit problem a spec names, or another subset of its project.

    Raises:
        ConfigurationError: for a project which is not loaded or a subset it
            does not have.
    """
    subset = spec.subset if subset is None else subset
    try:
        return load_project_ref(spec.project).fit(subset)
    except (ValueError, TypeError, KeyError) as err:
        message = err.args[0] if isinstance(err, KeyError) and err.args else err
        raise ConfigurationError(
            f"The fit problem '{subset}' of the project '{spec.project}' "
            f"is not resolved: {message}"
        ) from err
    except ConfigurationError as err:
        raise ConfigurationError(
            f"The fit problem '{subset}' of the project '{spec.project}' "
            f"is not resolved: {err}"
        ) from err


def _records_dir(fit: Path | None) -> Path:
    """Get the directory of the records of a fit from the input `fit`.

    Args:
        fit: a records directory, with `parameters.json`, or the out of a fit
            run, which has one in its directory `<opid>`.

    Raises:
        ConfigurationError: without the input or without records in it.
    """
    if fit is None:
        raise ConfigurationError(
            "The kind needs the records of a fit, the input 'fit' (--input fit=DIR)."
        )
    if (fit / PARAMETERS_FILE).exists():
        return fit
    candidates = (
        sorted(d for d in fit.iterdir() if (d / PARAMETERS_FILE).exists())
        if fit.is_dir()
        else []
    )
    if len(candidates) != 1:
        raise ConfigurationError(
            f"The input fit '{fit}' is no directory of the records of a fit: it "
            f"has no {PARAMETERS_FILE} and not exactly one directory with one, "
            f"it has {[d.name for d in candidates]}."
        )
    return candidates[0]


def _fit_opid(records: FitRecords, subset: str) -> str:
    """Get the id of a fit from its records, its subset without."""
    opt_result = records.opt_result
    if opt_result is not None and opt_result.opid:
        return opt_result.opid
    return subset


def _stored_fit(
    spec: FitProblemSpec, directory: Path, prepared: OptimizationProblem | None = None
) -> tuple[OptimizationProblem, FitSettings, ParameterSet]:
    """Get the problem, the settings and the best parameter set of a stored fit.

    The problem is the one of the studies the fit was restricted to and the
    settings are the ones the fit ran with, both stored in its records, see
    `sbmlsim.fit.cli.problem_of_records` and `sbmlsim.fit.cli.settings_of`.

    Args:
        spec: the spec, it names the problem.
        directory: the records of the fit.
        prepared: the problem just optimized in this process, if available.

    Returns:
        The problem, the settings and the first parameter set of
        `parameters.json`.

    Raises:
        ConfigurationError: if a study of the fit is no study of the problem.
    """
    from sbmlsim.fit.cli import (
        load_fit_records,
        load_parameter_sets,
        problem_of_records,
        settings_of,
    )

    if prepared is not None:
        best = load_parameter_sets([directory / PARAMETERS_FILE])[0]
        return prepared, prepared.settings_initialized, best
    definition = _definition(spec)
    records = load_fit_records(directory)
    try:
        problem = problem_of_records(
            definition, records, opid=_fit_opid(records, spec.subset)
        )
    except KeyError as err:
        raise ConfigurationError(
            f"The fit in '{directory}' is not a fit of the problem "
            f"'{spec.subset}': {err.args[0] if err.args else err}"
        ) from err
    settings = settings_of(definition, records)
    parameter_set = load_parameter_sets([directory / PARAMETERS_FILE])[0]
    return problem, settings, parameter_set


def _copy_records(directory: Path, ctx: RunContext) -> None:
    """Copy the records of a fit into the out, atomically, the ones it has."""
    for name in FIT_RECORDS:
        source, target = directory / name, ctx.out / name
        if not source.exists() or (target.exists() and source.samefile(target)):
            continue
        with atomic_path(target) as temporary:
            shutil.copyfile(source, temporary)


def _write_fisher(
    directory: Path,
    problem: OptimizationProblem,
    settings: FitSettings,
    parameter_set: ParameterSet,
    *,
    posterior: bool = False,
    **kwargs: Any,
) -> dict[str, Any]:
    """Compute the Fisher information, write `fisher.json` and summarize it.

    With `posterior` the Laplace approximation of the posterior from the
    information as well, `posterior.json`.
    """
    from sbmlsim.fit.fisher import fisher_information

    fisher = fisher_information(
        problem=problem, settings=settings, parameter_set=parameter_set, **kwargs
    )
    write_text_atomic(
        directory / FISHER_FILE, json.dumps(fisher.to_dict(), indent=2) + "\n"
    )
    condition = float(fisher.condition_number)
    summary: dict[str, Any] = {
        "rank": fisher.rank,
        # the condition number of a rank deficient information is infinite,
        # which JSON has not, so the summary says `null` as its file does
        "condition": condition if math.isfinite(condition) else None,
        # the forward sensitivities of the engine or the differences of python
        "jacobian_of": fisher.jacobian_of,
    }
    if posterior:
        summary.update(
            _write_posterior(
                directory,
                problem,
                settings,
                parameter_set,
                fisher,
                n_cores=kwargs.get("n_cores"),
            )
        )
    return summary


def _write_posterior(
    directory: Path,
    problem: OptimizationProblem,
    settings: FitSettings,
    parameter_set: ParameterSet,
    fisher: FisherInformation | None = None,
    n_cores: int | None = None,
) -> dict[str, Any]:
    """Compute the Laplace posterior, write `posterior.json` and summarize it.

    `n_cores` are the threads of sbmlsim-core which evaluate it, the workers of
    the run.
    """
    from sbmlsim.fit.posterior import posterior_laplace

    posterior = posterior_laplace(
        problem, settings, parameter_set, fisher=fisher, n_cores=n_cores
    )
    posterior.write(directory / POSTERIOR_FILE)
    return {"posterior_problems": len(posterior.problems)}


def _sample_summary(sample: PosteriorSample) -> dict[str, Any]:
    """Summarize the samples of a posterior: its problems and its diagnostics.

    The largest R-hat and the smallest effective sample size of the
    parameters which have one, `None` (the `null` of JSON) without.
    """
    rhat = [float(value) for value in sample.rhat if math.isfinite(value)]
    ess = [float(value) for value in sample.ess if math.isfinite(value)]
    return {
        "sample_problems": len(sample.problems),
        "sample_rhat": max(rhat) if rhat else None,
        "sample_ess": min(ess) if ess else None,
    }


def _sample_starts(spec: SampleSpec, records: Path) -> list[ParameterSet] | None:
    """Get the starts of the chains of a sampling, the best runs of the fit.

    Returns:
        The parameter sets of the best `starts` runs, `None` for the best run
        alone, the parameter set of the fit.

    Raises:
        ConfigurationError: for more than one start of a fit whose records
            have no runs.
    """
    if spec.starts <= 1:
        return None
    from sbmlsim.fit.cli import load_fit_records

    result = load_fit_records(records).opt_result
    if result is None:
        raise ConfigurationError(
            f"The chains of a sampling start at the best {spec.starts} runs of "
            f"the fit, but its records '{records}' have no '{RESULT_FILE}'."
        )
    return list(result.parameter_sets(size=spec.starts))


def _write_sample(
    directory: Path,
    problem: OptimizationProblem,
    settings: FitSettings,
    parameter_set: ParameterSet,
    spec: SampleSpec,
    n_cores: int | None = None,
    starts: Sequence[ParameterSet] | None = None,
) -> dict[str, Any]:
    """Sample the posterior, write `posterior_sample.json` and summarize it.

    Args:
        directory: the directory of the file.
        problem: the problem of the fit.
        settings: the settings the fit ran with.
        parameter_set: the best parameter set of the fit.
        spec: the settings of the sampling.
        n_cores: the threads of sbmlsim-core, the workers of the run.
        starts: the starts of the chains, the parameter set without.

    Returns:
        `sample_problems`, `sample_rhat` and `sample_ess`, see
        `_sample_summary`.
    """
    from sbmlsim.fit.sampling import posterior_sample

    sample = posterior_sample(
        problem,
        settings,
        parameter_set,
        method=spec.method,
        samples=spec.samples,
        seed=spec.seed,
        starts=starts,
        max_seconds=spec.max_seconds,
        n_cores=n_cores,
        **spec.options,
    )
    sample.write(directory / SAMPLE_FILE)
    return _sample_summary(sample)


# ----------------------------------------------------------------------------
# fit
# ----------------------------------------------------------------------------
def _check_opid(opid: str) -> None:
    """Check that the id of a fit is one plain path component.

    The records of a fit are written into `out/<opid>`, so an id which is
    empty, `.` or `..`, has a separator or is absolute would write them
    elsewhere.

    Raises:
        ConfigurationError: for such an id.
    """
    if (
        opid in ("", ".", "..")
        or "/" in opid
        or "\\" in opid
        or PurePosixPath(opid).is_absolute()
        or PureWindowsPath(opid).drive
    ):
        raise ConfigurationError(
            f"The id of a fit is the name of a directory in the output, without "
            f"a separator, not '{opid}'."
        )


#: the arguments of `run_optimization` a fit takes in `FitSpec.optimizer`
_RUNNER_ARGUMENTS: frozenset[str] = frozenset({"sampling", "serial", "show_progress"})


def _sampling(value: Any) -> SamplingType:
    """Get the sampling of the start values of a fit from a spec.

    Args:
        value: a `SamplingType`, its name (any case) or its value, as a YAML
            or JSON spec gives it.

    Raises:
        ConfigurationError: for a value which is no sampling.
    """
    from sbmlsim.fit.options import SamplingType

    if isinstance(value, SamplingType):
        return value
    if isinstance(value, str) and value.upper() in SamplingType.__members__:
        return SamplingType[value.upper()]
    if isinstance(value, int) and not isinstance(value, bool):
        try:
            return SamplingType(value)
        except ValueError:
            pass
    raise ConfigurationError(
        f"The sampling {value!r} of the optimizer is none of "
        f"{list(SamplingType.__members__)}."
    )


def _optimizer_arguments(spec: FitSpec) -> dict[str, Any]:
    """Get the arguments of the optimizer of a fit, its `sampling` a `SamplingType`.

    Raises:
        ConfigurationError: for a sampling which is no `SamplingType`.
    """
    arguments = dict(spec.optimizer)
    if "sampling" in arguments:
        arguments["sampling"] = _sampling(arguments["sampling"])
    return arguments


def _plan_fisher(spec: FisherSpec) -> FisherSpec:
    """Plan the Fisher information of a fit: the seed of its sampling.

    A sampling without a seed gets one, so every run of the plan samples the
    same chains; a spec without a sampling needs nothing planned.
    """
    if spec.sample is None or spec.sample.seed is not None:
        return spec
    seed = int(np.random.default_rng().integers(2**31))
    return spec.model_copy(
        update={"sample": spec.sample.model_copy(update={"seed": seed})}
    )


def _check_fit_arguments(spec: FitSpec, definition: FitDefinition) -> None:
    """Check the studies and the arguments of the optimizer of a fit.

    Raises:
        ConfigurationError: for a study which is no study of the problem, an
            argument of the optimizer which is a setting of the spec, one
            which the optimizer does not accept.
    """
    import inspect

    from sbmlsim.fit.cli import ALGORITHM_KWARGS, ALGORITHMS, run_fit
    from sbmlsim.fit.optimization import OptimizationProblem
    from sbmlsim.fit.runner import run_optimization

    if spec.studies:
        try:
            definition.collections(study_ids=spec.studies)
        except KeyError as err:
            raise ConfigurationError(
                f"The studies of the fit are invalid: "
                f"{err.args[0] if err.args else err}"
            ) from err
    # the arguments of the runner which `run_fit` does not set, e.g. the
    # sampling of the start values, are arguments of a fit as well
    runner_arguments = set(inspect.signature(run_optimization).parameters)
    fixed = sorted(
        set(spec.optimizer)
        & (set(inspect.signature(run_fit).parameters) | runner_arguments)
        - {"kwargs", *_RUNNER_ARGUMENTS}
    )
    if fixed:
        raise ConfigurationError(
            f"The arguments {fixed} of the optimizer are settings of the fit, "
            "set them in the spec."
        )
    algorithm = ALGORITHMS[spec.algorithm]
    arguments = {
        name: value
        for name, value in {**ALGORITHM_KWARGS[algorithm], **spec.optimizer}.items()
        if name not in runner_arguments
    }
    try:
        OptimizationProblem.check_optimizer_arguments(algorithm, arguments)
    except ValueError as err:
        raise ConfigurationError(str(err)) from err


def _start_point(spec: FitSpec, definition: FitDefinition) -> dict[str, float]:
    """Get the point a fit starts from, see `start_point`.

    Raises:
        ConfigurationError: for a start which is no point, file or fit, or
            whose values are no start values of the parameters of the fit.
    """
    from sbmlsim.fit.project_fits import start_point

    assert spec.start is not None
    try:
        return start_point(load_project_ref(spec.project), definition, spec.start)
    except (ValueError, OSError) as err:
        raise ConfigurationError(f"The start of the fit is invalid: {err}") from err


def _fixed(
    spec: FitSpec, definition: FitDefinition
) -> tuple[list[str], dict[str, float]]:
    """Get the adopted fits a fit keeps fixed and their values, see `fixed_values`.

    The ones of a planned spec, else read from the project.

    Raises:
        ConfigurationError: if the records of the adopted fits are not read.
    """
    if not spec.record_adopted:
        return [], {}
    if spec.fixed_fits is not None:
        return list(spec.fixed_fits), dict(spec.fixed_values or {})
    return _adopted_values(spec, definition)


def _adopted_values(
    spec: FitProblemSpec, definition: FitDefinition
) -> tuple[list[str], dict[str, float]]:
    """Get the adopted fits of the other subsets of the project and their values.

    Raises:
        ConfigurationError: if the records of the adopted fits are not read.
    """
    from sbmlsim.fit.project_fits import fixed_values

    try:
        return fixed_values(load_project_ref(spec.project), spec.subset, definition)
    except (ValueError, OSError) as err:
        raise ConfigurationError(
            f"The adopted fits of '{spec.project}' are not read: {err}"
        ) from err


def _check_start(spec: FitSpec, definition: FitDefinition) -> None:
    """Check that a fit can start from its start.

    Raises:
        ConfigurationError: for a start of differential evolution, of several
            repeats, with a sampling of the optimizer or which is invalid.
    """
    if spec.start is None:
        return
    if spec.algorithm != "LSQ":
        raise ConfigurationError(
            "The start is the start of least squares; differential evolution "
            "draws its population from the bounds."
        )
    if spec.repeats != 1:
        raise ConfigurationError(
            "The start starts every repeat from the point, the repeats would be "
            "identical: give one repeat."
        )
    if "sampling" in spec.optimizer:
        raise ConfigurationError(
            "A fit with a start samples no start values, it has no 'sampling'."
        )


def _check_remainders(
    spec: FitSpec, definition: FitDefinition, fixed: dict[str, float]
) -> None:
    """Check that the bounds of a fit let no remainder of a model become negative.

    Every variant of the project is checked, see `remainder_problems`; a
    project without model variants has no model to check, which is logged.

    Raises:
        ConfigurationError: naming the remainders which can become negative.
    """
    from sbmlsim.fit.project_fits import remainder_problems

    project = load_project_ref(spec.project)
    if not project.variants:
        logger.info(
            "'%s': the project '%s' has no model variants, the remainders of "
            "its models are not checked.",
            spec.subset,
            project.name,
        )
        return
    problems = list(
        dict.fromkeys(
            problem
            for variant in project.variants
            for problem in remainder_problems(
                project.variant_path(variant), definition.parameters, fixed
            )
        )
    )
    if problems:
        raise ConfigurationError("; ".join(problems))


def _plan_opid(spec: FitSpec) -> str:
    """Get the id of a fit: the subset, or the id of a fit when it is adopted.

    Raises:
        ConfigurationError: for an id which is no name of a directory, or an
            adopted fit whose id is not the id of a fit of its subset.
    """
    from sbmlsim.fit.result import fit_id, fit_subset

    if spec.opid is None:
        opid = fit_id(spec.subset) if spec.adopt else spec.subset
    else:
        opid = spec.opid
    _check_opid(opid)
    if spec.adopt:
        try:
            subset = fit_subset(opid)
        except ValueError as err:
            raise ConfigurationError(
                f"An adopted fit has the id of a fit: {err}"
            ) from err
        if subset != spec.subset:
            raise ConfigurationError(
                f"The adopted fit '{opid}' is a fit of '{subset}', not of the "
                f"problem '{spec.subset}'."
            )
    return opid


def _plan_fit(spec: FitSpec) -> FitSpec:
    """Plan a fit: its id, its seed and its units.

    Raises:
        ConfigurationError: for an unknown problem or study, an id which is
            no name of a directory, invalid arguments of the optimizer, an
            invalid start or profile settings, an adopted fit without its identifiability and a remainder which can
            become negative.
    """
    definition = _definition(spec)
    opid = _plan_opid(spec)
    _check_fit_arguments(spec, definition)
    _check_start(spec, definition)
    start = None if spec.start is None else _start_point(spec, definition)
    from sbmlsim.fit.provenance import start_name

    # the provenance records the name of the start, no path of the machine
    start_from = (
        spec.start_from
        if spec.start_from is not None or not isinstance(spec.start, str)
        else start_name(spec.start)
    )
    if spec.identifiability:
        _profile_settings(spec.profile)
        if spec.profile.pids is not None:
            # the fit profiles the problem it fits, of its studies
            noise = _noise_parameters(
                _definition_problem(definition, spec.subset, spec.studies),
                definition.settings,
            )
            _check_pids(spec.profile.pids, definition, noise, spec.subset)
    elif spec.adopt:
        raise ConfigurationError(
            "An adopted fit carries the uncertainty of its parameters: adopt a "
            "fit with its 'identifiability'."
        )
    fixed_fits, fixed = _fixed(spec, definition)
    _check_remainders(spec, definition, fixed)
    seed = (
        spec.seed
        if spec.seed is not None
        else int(np.random.default_rng().integers(2**31))
    )
    optimizer = _optimizer_arguments(spec)
    if "sampling" in optimizer:
        # the name, which the JSON of the planned spec keeps
        optimizer["sampling"] = optimizer["sampling"].name
    return spec.model_copy(
        update={
            "opid": opid,
            "seed": seed,
            # the chains of a sampling without a seed are the ones of the seed
            # of the fit, so a resume samples the same ones
            "sample": (
                spec.sample
                if spec.sample is None or spec.sample.seed is not None
                else spec.sample.model_copy(update={"seed": seed})
            ),
            "units": len(unit_blocks(spec.repeats)),
            "optimizer": optimizer,
            "start": start,
            "start_from": start_from,
            "fixed_fits": fixed_fits if spec.record_adopted else None,
            "fixed_values": fixed if spec.record_adopted else None,
        }
    )


def _planned_fit(spec: FitSpec) -> tuple[str, list[range]]:
    """Get the id and the blocks of repeats of a planned fit.

    Raises:
        ConfigurationError: for a spec which is not planned.
        PlanMismatch: for units which are not the blocks of the repeats.
    """
    if spec.opid is None or spec.seed is None or spec.units is None:
        raise ConfigurationError("The spec of the fit is not planned: plan it first.")
    _check_opid(spec.opid)
    blocks = unit_blocks(spec.repeats)
    if spec.units != len(blocks):
        raise PlanMismatch(
            f"The fit has {spec.units} units, its {spec.repeats} repeats are "
            f"{len(blocks)} units; plan the spec again."
        )
    return spec.opid, blocks


def _runs_dir(ctx: RunContext, opid: str) -> Path:
    """Get the directory of the repeats of a fit."""
    return ctx.out / opid / "runs"


def _run_file(ctx: RunContext, opid: str, k: int) -> Path:
    """Get the file of the repeat `k` of a fit, see `run_optimization`."""
    return _runs_dir(ctx, opid) / f"{opid}_run_{k}.json"


def _run_repeats(
    spec: FitSpec, opid: str, ctx: RunContext, indices: list[int], n_cores: int
) -> OptimizationProblem:
    """Run repeats of a fit and return the initialized problem for local analyses.

    Raises:
        KeyboardInterrupt: if the fit was interrupted (Ctrl-C), also after
            some of the repeats finished, which are kept.
        RuntimeError: naming the repeats which were lost otherwise, e.g. a
            repeat whose file could not be written.
    """
    from sbmlsim.fit.cli import ALGORITHMS, run_fit
    from sbmlsim.fit.options import SamplingType
    from sbmlsim.fit.project_fits import FIXED_FITS, with_start

    logger.info("'%s': the repeats %s of %d run.", opid, indices, spec.repeats)
    definition = _definition(spec)
    optimizer = _optimizer_arguments(spec)
    arguments: dict[str, Any] = {}
    if spec.start is not None:
        if not isinstance(spec.start, dict):
            raise ConfigurationError(
                "The start of the fit is not planned: plan the spec first."
            )
        # the point the plan resolved, so every unit and a resume start alike
        definition = with_start(definition, spec.start)
        optimizer["sampling"] = SamplingType.START
        arguments["start"] = (
            spec.start_from if spec.start_from is not None else spec.start
        )
    fixed_fits, fixed = _fixed(spec, definition)
    if spec.record_adopted:
        arguments[FIXED_FITS] = fixed_fits
    runs = run_fit(
        definition,
        opid=opid,
        algorithm=ALGORITHMS[spec.algorithm],
        size=spec.repeats,
        n_cores=n_cores,
        seed=spec.seed,
        study_ids=spec.studies,
        timeout=spec.timeout,
        output_dir=ctx.out,
        arguments=arguments,
        fixed_values=fixed,
        indices=indices,
        sources=ctx.provenance,
        **optimizer,
    )
    if any(fit_run.result.interrupted for fit_run in runs.values()):
        raise KeyboardInterrupt
    lost = [k for k in indices if not _run_file(ctx, opid, k).exists()]
    if lost:
        raise RuntimeError(
            f"'{opid}': the repeats {lost} were lost, see the log; the run with "
            "--resume, or the unit again, runs them again and keeps the others."
        )
    return runs[opid].problem


def _compute_fit_unit(spec: FitSpec, index: int, ctx: RunContext) -> None:
    """Run the block of repeats of a unit serially, the ones without a file."""
    opid, blocks = _planned_fit(spec)
    missing = [k for k in blocks[index] if not _run_file(ctx, opid, k).exists()]
    if missing:
        _run_repeats(spec, opid, ctx, missing, n_cores=1)


def _merge_fit(
    spec: FitSpec, ctx: RunContext, *, prepared: OptimizationProblem | None = None
) -> dict[str, Any]:
    """Merge the repeats of a fit into its records.

    Raises:
        MissingUnits: naming the units with repeats without a file.
        FitFailedError: naming the failures, if no run of the fit reached a
            finite cost; its records are written before.
    """
    from sbmlsim.fit.result import FitFailedError, OptimizationResult
    from sbmlsim.fit.runner import report_failures

    opid, blocks = _planned_fit(spec)
    missing = [
        index
        for index, block in enumerate(blocks)
        if not all(_run_file(ctx, opid, k).exists() for k in block)
    ]
    if missing:
        raise MissingUnits(missing, len(blocks))
    result = OptimizationResult.from_directory(_runs_dir(ctx, opid), sid=opid)
    records = ctx.out / opid
    write_text_atomic(records / RESULT_FILE, str(result.to_json()))
    write_text_atomic(records / PARAMETERS_FILE, str(result.parameter_sets().to_json()))
    with atomic_path(records / FITS_FILE) as temporary:
        result.to_tsv(temporary)
    if result.failed:
        # the records are written, with the failed runs and their messages,
        # and nothing is computed on a fit without a finite cost: the run
        # fails with the code of a failed analysis
        raise FitFailedError(result.failure_message())
    report_failures(result)
    df = result.df_fits
    summary: dict[str, Any] = {
        "opid": opid,
        "repeats": spec.repeats,
        "converged": int(df.success.astype(bool).sum()),
        # the runs without a finite cost, see `OptimizationResult.failed_runs`
        "failed": len(result.failed_runs),
        "best_cost": float(df.cost.iloc[0]),
        # where the optimizer of the repeats ran, `engine` or `python`
        "optimizer_of": result.optimizer_of,
    }
    if spec.identifiability:
        summary.update(_fit_identifiability(spec, records, ctx, prepared))
    if spec.posterior:
        summary.update(_fit_posterior(spec, records, ctx, prepared))
    if spec.sample is not None:
        summary.update(_fit_sample(spec, spec.sample, records, ctx, prepared))
    if spec.report:
        _fit_report(spec, opid, records, ctx, prepared)
    if spec.adopt:
        _adopt(spec, spec.subset, opid, records, ctx, force=True)
        summary["adopted"] = f"{FITS_DIR}/{opid}"
    return summary


def _fit_identifiability(
    spec: FitSpec, records: Path, ctx: RunContext, prepared: OptimizationProblem | None
) -> dict[str, Any]:
    """Profile the parameters of the best run of a fit, with its Fisher information.

    The records of the fit get `identifiability.json` and, with `fisher`,
    `fisher.json`; a resumed run keeps the ones which exist.
    """
    from sbmlsim.fit.identifiability import IdentifiabilityResult, profile_likelihood

    problem, settings, parameter_set = _stored_fit(spec, records, prepared)
    path = records / IDENTIFIABILITY_FILE
    if ctx.resume and path.exists():
        result = IdentifiabilityResult.from_json(path)
    else:
        result = profile_likelihood(
            problem=problem,
            settings=settings,
            parameter_set=parameter_set,
            profile_settings=_profile_settings(spec.profile),
            pids=spec.profile.pids,
            n_cores=ctx.workers or available_cpus(),
        )
        write_text_atomic(path, str(result.to_json()) + "\n")
    summary: dict[str, Any] = {
        "n_identifiable": result.n_identifiable,
        "n_parameters": len(result.profiles),
        # a better optimum beyond the threshold: no confidence intervals, and
        # the fit is not adopted (#946)
        "not_converged": result.not_converged,
        # where the profiles were walked, `engine` or `python`
        "profiles_of": result.profiles_of,
    }
    if spec.fisher and not (ctx.resume and (records / FISHER_FILE).exists()):
        summary.update(
            _write_fisher(
                records,
                problem,
                settings,
                parameter_set,
                alpha=result.settings.alpha,
                n_cores=ctx.workers or available_cpus(),
                require_sensitivities=spec.require_sensitivities,
            )
        )
    return summary


def _fit_posterior(
    spec: FitSpec, records: Path, ctx: RunContext, prepared: OptimizationProblem | None
) -> dict[str, Any]:
    """Compute the Laplace posterior of the best run of a fit into its records.

    The Fisher information of the records is reused when the fit computed it
    with its profiles; a resumed run keeps a posterior which exists.
    """
    from sbmlsim.fit.fisher import FisherInformation

    path = records / POSTERIOR_FILE
    if ctx.resume and path.exists():
        return {}
    problem, settings, parameter_set = _stored_fit(spec, records, prepared)
    fisher_path = records / FISHER_FILE
    fisher = (
        FisherInformation.from_dict(json.loads(fisher_path.read_text(encoding="utf-8")))
        if spec.identifiability and spec.fisher and fisher_path.exists()
        else None
    )
    return _write_posterior(
        records,
        problem,
        settings,
        parameter_set,
        fisher,
        n_cores=ctx.workers or available_cpus(),
    )


def _fit_sample(
    spec: FitSpec,
    sample: SampleSpec,
    records: Path,
    ctx: RunContext,
    prepared: OptimizationProblem | None,
) -> dict[str, Any]:
    """Sample the posterior from the best run of a fit into its records.

    A resumed run keeps the samples which exist and summarizes them.
    """
    path = records / SAMPLE_FILE
    if ctx.resume and path.exists():
        from sbmlsim.fit.sampling import PosteriorSample

        return _sample_summary(PosteriorSample.read(path))
    problem, settings, parameter_set = _stored_fit(spec, records, prepared)
    return _write_sample(
        records,
        problem,
        settings,
        parameter_set,
        sample,
        n_cores=ctx.workers or available_cpus(),
        starts=_sample_starts(sample, records),
    )


def _fit_report(
    spec: FitSpec,
    opid: str,
    records: Path,
    ctx: RunContext,
    prepared: OptimizationProblem | None,
) -> None:
    """Write the report of a fit into its records, with the context of the project."""
    from sbmlsim.fit.cli import load_fit_records, records_context, report_from_records

    definition = _definition(spec)
    loaded = load_fit_records(records)
    report = report_from_records(
        definition,
        records,
        opid=opid,
        records=loaded,
        problem=prepared,
        take_problem=prepared is not None,
        context=records_context(load_project_ref(spec.project))(
            spec.subset, definition, loaded
        ),
        mapping_figures=spec.mapping_figures,
    )
    report.create(output_dir=ctx.out, name=opid)


def _adopt(
    spec: FitProblemSpec | AdoptSpec,
    subset: str,
    opid: str,
    records: Path,
    ctx: RunContext,
    *,
    force: bool,
) -> None:
    """Adopt a fit: its record into `fits/<opid>` and `adopted.json` into the out.

    Args:
        spec: the spec, it names the project.
        subset: the subset of the fit.
        opid: the id of the fit.
        records: the records of the fit.
        ctx: the context of the run.
        force: adopt a fit which the project has adopted already.

    Raises:
        ConfigurationError: if the adopted fits of the project are not read,
            the project has adopted the fit already and `force` is not set,
            the fit has no record of the uncertainty of its parameters, or it
            did not converge: its profiles found a better optimum beyond the
            threshold (`sbmlsim.fit.records.NotConvergedError`).
    """
    from sbmlsim.fit.records import NotConvergedError, adopt_fit
    from sbmlsim.project import ADOPTED_FILE, write_adopted

    project = load_project_ref(spec.project)
    try:
        adopted = project.adopted_fits()
    except ValueError as err:
        raise ConfigurationError(
            f"The adopted fits of '{spec.project}' are not read: {err}"
        ) from err
    if (
        not force
        and project.fits_dir is not None
        and (project.fits_dir / opid).exists()
    ):
        raise ConfigurationError(
            f"The fit '{opid}' is adopted already: {project.fits_dir / opid}; "
            "'force' adopts it again."
        )
    try:
        # the out of a resumed run has the record already
        adopt_fit(records, ctx.out / FITS_DIR, force=True, fit_id=opid)
    except FileNotFoundError as err:
        raise ConfigurationError(f"The fit '{opid}' is not adopted: {err}") from err
    except NotConvergedError as err:
        raise ConfigurationError(str(err)) from err
    write_adopted(ctx.out / ADOPTED_FILE, {**adopted, subset: opid})


def _run_fit(spec: FitSpec, ctx: RunContext) -> dict[str, Any]:
    """Run the repeats of a fit, with `resume` the ones without a file, and merge."""
    opid, _ = _planned_fit(spec)
    missing = [
        k
        for k in range(spec.repeats)
        if not (ctx.resume and _run_file(ctx, opid, k).exists())
    ]
    prepared = None
    if missing:
        prepared = _run_repeats(
            spec, opid, ctx, missing, n_cores=ctx.workers or available_cpus()
        )
        # A resume can mix earlier records with new repeats. A start override
        # changes the optimizer's definition but not the one used for reporting.
        if ctx.resume or spec.start is not None:
            prepared = None
    return _merge_fit(spec, ctx, prepared=prepared)


# ----------------------------------------------------------------------------
# identifiability
# ----------------------------------------------------------------------------
def _profile_settings(spec: ProfileSpec) -> ProfileSettings:
    """Get the settings of the profiles of a spec.

    Raises:
        ConfigurationError: for settings out of their range.
    """
    from sbmlsim.fit.identifiability import ProfileSettings

    try:
        settings = ProfileSettings(
            alpha=spec.alpha,
            degrees_of_freedom=spec.degrees_of_freedom,
            initial_step=spec.initial_step,
            min_step=spec.min_step,
            max_step=spec.max_step,
            step_factor=spec.step_factor,
            max_cost_fraction=spec.max_cost_fraction,
            max_points=spec.max_points,
            flatness=spec.flatness,
            reoptimize=spec.reoptimize,
            timeout=spec.timeout,
            optimizer_kwargs=spec.optimizer,
        )
    except ValueError as err:
        raise ConfigurationError(f"The profile settings are invalid: {err}") from err
    return settings


def _plan_identifiability(spec: IdentifiabilitySpec) -> IdentifiabilitySpec:
    """Plan the profiles: the parameters, one unit each.

    The parameters are the ones of the problem, as `profile_likelihood` of a
    fit profiles them: of the definition and the noise parameters of its error
    models (`noise_parameters`). The noise parameters are the ones of the
    problem of the records of the fit when the spec has them (the input
    `fit`), else of the problem of the definition and its `studies` with the
    settings of the definition, which the fit of the run layer runs with.

    Raises:
        ConfigurationError: for invalid profile settings, a study which is no
            study of the problem and parameters which are no distinct
            parameters of the problem.
    """
    from sbmlsim.fit.derived import group_parameters, hook_summaries

    definition = _definition(spec)
    _profile_settings(spec)
    if spec.studies:
        try:
            definition.collections(study_ids=spec.studies)
        except KeyError as err:
            raise ConfigurationError(
                f"The studies of the profiles are invalid: "
                f"{err.args[0] if err.args else err}"
            ) from err
    if spec.fit is None:
        problem = _definition_problem(definition, spec.subset, spec.studies)
        settings = definition.settings
    else:
        problem, settings, _ = _stored_fit(spec, _records_dir(spec.fit))
    noise = _noise_parameters(problem, settings)
    pids = spec.pids
    if pids is None:
        single, _ = group_parameters(
            definition.parameters, hook_summaries(definition.hybridizations)
        )
        # the noise parameters are no elements of a network, they follow the
        # parameters of the definition, as in the problem
        pids = [*(p.pid for p in single), *noise]
    _check_pids(pids, definition, noise, spec.subset)
    return spec.model_copy(
        update={"pids": list(pids), "units": len(pids), "noise_parameters": noise}
    )


def _definition_problem(
    definition: FitDefinition, subset: str, studies: list[str] | None
) -> OptimizationProblem:
    """Get the uninitialized problem of a definition and its studies, all without."""
    return definition.problem(
        opid=subset,
        mapping_collections=definition.collections(study_ids=studies),
    )


def _noise_parameters(problem: OptimizationProblem, settings: FitSettings) -> list[str]:
    """Get the ids of the noise parameters of a problem, without loading its models.

    See `OptimizationProblem.noise_pids`.

    Raises:
        ConfigurationError: for fit mappings whose error groups are refused.
    """
    try:
        return problem.noise_pids(settings)
    except ValueError as err:
        raise ConfigurationError(
            f"The noise parameters of the problem '{problem.opid}' are not "
            f"resolved: {err}"
        ) from err


def _check_pids(
    pids: list[str], definition: FitDefinition, noise: list[str], subset: str
) -> None:
    """Check the parameters to profile: of the definition and the noise parameters.

    Raises:
        ConfigurationError: for no parameters or parameters which are not
            distinct parameters of the problem.
    """
    known = [*(p.pid for p in definition.parameters), *noise]
    unknown = [pid for pid in pids if pid not in known]
    if unknown or not pids or len(set(pids)) != len(pids):
        raise ConfigurationError(
            f"The parameters to profile {pids} are not distinct parameters of "
            f"the problem '{subset}', which has {known}."
        )


def _check_noise_parameters(
    spec: IdentifiabilitySpec, problem: OptimizationProblem, settings: FitSettings
) -> None:
    """Check that the stored fit has the noise parameters the plan resolved.

    The plan resolves them from the problem of the definition and the studies
    of the spec without the records of the fit; a fit of other studies or of
    other settings has others, whose profiles the plan would miss or which it
    would profile in vain.

    Args:
        spec: the planned spec.
        problem: the problem of the stored fit.
        settings: the settings of the stored fit.

    Raises:
        PlanMismatch: naming the noise parameters which differ.
    """
    planned_noise = spec.noise_parameters or []
    stored = _noise_parameters(problem, settings)
    if set(stored) == set(planned_noise):
        return
    missing = [pid for pid in stored if pid not in planned_noise]
    extra = [pid for pid in planned_noise if pid not in stored]
    raise PlanMismatch(
        f"The plan of the profiles has the noise parameters {planned_noise}, the "
        f"stored fit has {stored}: the plan misses {missing} and has {extra} "
        f"which the fit has not. The plan resolved them from the definition and "
        f"the studies {spec.studies or 'all'} without the records of the fit; "
        f"plan with the records (--input fit=DIR) or with the studies of the fit."
    )


def _planned_pids(spec: IdentifiabilitySpec) -> list[str]:
    """Get the parameters of planned profiles.

    Raises:
        ConfigurationError: for a spec which is not planned.
        PlanMismatch: for units which are not the parameters.
    """
    if spec.pids is None or spec.units is None or spec.noise_parameters is None:
        raise ConfigurationError(
            "The spec of the profiles is not planned: plan it first."
        )
    if spec.units != len(spec.pids):
        raise PlanMismatch(
            f"The profiles have {spec.units} units, their {len(spec.pids)} "
            "parameters are one unit each; plan the spec again."
        )
    return list(spec.pids)


def _profile_file(ctx: RunContext, pid: str) -> Path:
    """Get the file of the profile of a parameter."""
    return ctx.out / PROFILES_DIR / f"{pid}.json"


def _profile(
    spec: IdentifiabilitySpec, ctx: RunContext, pids: list[str], n_cores: int
) -> None:
    """Profile parameters, every profile written to its file.

    sbmlsim-core walks the profiles of `pids` in one analysis and answers with
    all of them, so the files are written once the analysis answered, one per
    profile; a resumed run walks the profiles which have no file.
    """
    from sbmlsim.fit.identifiability import IdentifiabilityResult, profile_likelihood

    problem, settings, parameter_set = _stored_fit(spec, _records_dir(spec.fit))
    _check_noise_parameters(spec, problem, settings)
    (ctx.out / PROFILES_DIR).mkdir(parents=True, exist_ok=True)

    def write(part: IdentifiabilityResult) -> None:
        for pid in part.profiles:
            write_text_atomic(_profile_file(ctx, pid), str(part.to_json()) + "\n")

    profile_likelihood(
        problem=problem,
        settings=settings,
        parameter_set=parameter_set,
        profile_settings=_profile_settings(spec),
        pids=pids,
        n_cores=n_cores,
        on_profile=write,
    )


def _compute_identifiability_unit(
    spec: IdentifiabilitySpec, index: int, ctx: RunContext
) -> None:
    """Profile the parameter of a unit, unless its file exists."""
    pid = _planned_pids(spec)[index]
    if not _profile_file(ctx, pid).exists():
        _profile(spec, ctx, [pid], n_cores=1)


def _merge_identifiability(
    spec: IdentifiabilitySpec, ctx: RunContext
) -> dict[str, Any]:
    """Combine the profiles, copy the records of the fit, add its Fisher information.

    Raises:
        MissingUnits: naming the units whose profile has no file.
    """
    from sbmlsim.fit.identifiability import IdentifiabilityResult

    pids = _planned_pids(spec)
    directory = _records_dir(spec.fit)
    problem, settings, parameter_set = _stored_fit(spec, directory)
    _check_noise_parameters(spec, problem, settings)
    missing = [k for k, pid in enumerate(pids) if not _profile_file(ctx, pid).exists()]
    if missing:
        raise MissingUnits(missing, len(pids))
    result = IdentifiabilityResult.combine(
        [IdentifiabilityResult.from_json(_profile_file(ctx, pid)) for pid in pids]
    )
    write_text_atomic(ctx.out / IDENTIFIABILITY_FILE, str(result.to_json()) + "\n")
    _copy_records(directory, ctx)
    summary: dict[str, Any] = {
        "n_identifiable": result.n_identifiable,
        "n_parameters": len(pids),
        # a better optimum beyond the threshold: no confidence intervals (#946)
        "not_converged": result.not_converged,
        "profiles_of": result.profiles_of,
    }
    if spec.fisher:
        summary.update(
            _write_fisher(
                ctx.out,
                problem,
                settings,
                parameter_set,
                alpha=spec.alpha,
                n_cores=ctx.workers or available_cpus(),
                require_sensitivities=spec.require_sensitivities,
            )
        )
    return summary


def _run_identifiability(spec: IdentifiabilitySpec, ctx: RunContext) -> dict[str, Any]:
    """Profile the parameters, with `resume` the ones without a file, and merge."""
    pids = _planned_pids(spec)
    missing = [
        pid for pid in pids if not (ctx.resume and _profile_file(ctx, pid).exists())
    ]
    if missing:
        _profile(spec, ctx, missing, n_cores=ctx.workers or available_cpus())
    return _merge_identifiability(spec, ctx)


# ----------------------------------------------------------------------------
# fisher, report, petab
# ----------------------------------------------------------------------------
def _run_fisher(spec: FisherSpec, ctx: RunContext) -> dict[str, Any]:
    """Compute the Fisher information and copy the records of the fit."""
    directory = _records_dir(spec.fit)
    problem, settings, parameter_set = _stored_fit(spec, directory)
    summary = _write_fisher(
        ctx.out,
        problem,
        settings,
        parameter_set,
        posterior=spec.posterior,
        step=spec.step,
        n_cores=ctx.workers or available_cpus(),
        require_sensitivities=spec.require_sensitivities,
    )
    if spec.sample is not None:
        summary.update(
            _write_sample(
                ctx.out,
                problem,
                settings,
                parameter_set,
                spec.sample,
                n_cores=ctx.workers or available_cpus(),
                starts=_sample_starts(spec.sample, directory),
            )
        )
    _copy_records(directory, ctx)
    return summary


def _run_report(spec: ReportSpec, ctx: RunContext) -> dict[str, Any]:
    """Write the report of the records of a fit into `report/`.

    With `adopted` the report of every adopted fit of the project, of the
    subset if the spec names one, into the directory of its subset.

    Raises:
        ConfigurationError: for a project without adopted fits or an adopted
            fit without its record.
    """
    from sbmlsim.fit.cli import load_fit_records, records_context, report_from_records
    from sbmlsim.fit.evaluation import Grouping
    from sbmlsim.project import ALL_SUBSETS

    project = load_project_ref(spec.project)
    context = records_context(project)
    groupings = (
        None
        if spec.group_by is None
        else [Grouping.by(*columns) for columns in spec.group_by]
    )
    if not spec.adopted:
        subset = spec.subset
        directory = _records_dir(spec.fit)
        definition = _definition(spec)
        records = load_fit_records(directory)
        report = report_from_records(
            definition,
            directory,
            opid=_fit_opid(records, subset),
            records=records,
            context=context(subset, definition, records),
            mapping_figures=spec.mapping_figures,
            groupings=groupings,
        )
        path = report.create(output_dir=ctx.out, name=REPORT_NAME)
        return {"report": path.relative_to(ctx.out).as_posix()}

    try:
        adopted = project.adopted_fits()
    except ValueError as err:
        raise ConfigurationError(
            f"The adopted fits of '{spec.project}' are not read: {err}"
        ) from err
    if spec.subset != ALL_SUBSETS:
        adopted = {k: v for k, v in adopted.items() if k == spec.subset}
    if not adopted:
        raise ConfigurationError(
            f"The project '{spec.project}' has no adopted fit"
            + ("." if spec.subset == ALL_SUBSETS else f" of '{spec.subset}'.")
        )
    reports: dict[str, str] = {}
    for subset, fit_id in adopted.items():
        try:
            directory = project.adopted_record(fit_id)
        except (ValueError, FileNotFoundError) as err:
            raise ConfigurationError(
                f"The adopted fit '{fit_id}' is not reported: {err}"
            ) from err
        definition = _definition(spec, subset)
        records = load_fit_records(directory)
        report = report_from_records(
            definition,
            directory,
            opid=subset,
            records=records,
            context=context(subset, definition, records),
            mapping_figures=spec.mapping_figures,
            groupings=groupings,
        )
        path = report.create(output_dir=ctx.out, name=fit_id)
        reports[subset] = path.relative_to(ctx.out).as_posix()
    return {"reports": reports}


def _run_adopt(spec: AdoptSpec, ctx: RunContext) -> dict[str, Any]:
    """Adopt a finished fit: its record into `fits/<fit id>` and `adopted.json`.

    The id of the fit is the id of its result, else the name of its records
    directory, and has the form of the id of a fit of a subset of the project.

    Raises:
        ConfigurationError: for an input which is no records of a fit, an id
            which is no id of a fit of a subset of the project, a fit the
            project has adopted already without `force`, and a fit without
            the uncertainty of its parameters.
    """
    from sbmlsim.fit.cli import load_fit_records
    from sbmlsim.fit.result import fit_subset

    records = _records_dir(spec.fit)
    opid = _fit_opid(load_fit_records(records), records.name)
    try:
        subset = fit_subset(opid)
    except ValueError as err:
        raise ConfigurationError(f"The fit is not adopted: {err}") from err
    try:
        load_project_ref(spec.project).fit(subset)
    except (KeyError, TypeError, ValueError) as err:
        raise ConfigurationError(
            f"The fit '{opid}' is no fit of a subset of '{spec.project}': "
            f"{err.args[0] if err.args else err}"
        ) from err
    _check_opid(opid)
    _adopt(spec, subset, opid, records, ctx, force=spec.force)
    return {"subset": subset, "opid": opid, "adopted": f"{FITS_DIR}/{opid}"}


def _run_petab(spec: PetabSpec, ctx: RunContext) -> dict[str, Any]:
    """Write the problem as PEtab v2, from the best parameters of a given fit.

    The README of the problem names where its values come from: the best
    parameters of the fit, or the start values of the fit problem, and the
    adopted fits whose values it keeps fixed.
    """
    from sbmlsim.fit.cli import load_fit_records
    from sbmlsim.fit.petab_v2.export import (
        PROBLEM_DIRS,
        YAML_FILE,
        PetabExporter,
        to_petab_problems,
    )
    from sbmlsim.fit.petab_v2.readme import README_FILE
    from sbmlsim.fit.project_fits import recorded_fixed_fits

    if spec.fit is None:
        definition = _definition(spec)
        # the problem a fit of the subset optimizes, see `_fixed`
        fixed_fits, fixed = _adopted_values(spec, definition)
        problem = definition.problem(opid=spec.subset, fixed_values=fixed)
        settings, parameter_set = definition.settings, None
        origin = f"the start values of the fit problem `{spec.subset}`, no fit"
    else:
        directory = _records_dir(spec.fit)
        problem, settings, parameter_set = _stored_fit(spec, directory)
        fixed_fits = list(recorded_fixed_fits(load_fit_records(directory)))
        origin = f"the best parameters of the fit `{problem.opid}`"
    if fixed_fits:
        origin += (
            ", with the values of the adopted "
            + ("fit " if len(fixed_fits) == 1 else "fits ")
            + ", ".join(f"`{fit_id}`" for fit_id in fixed_fits)
            + " fixed"
        )
    out = ctx.out.resolve()
    if spec.split:
        exporters = to_petab_problems(
            problem,
            ctx.out / PETAB_DIR,
            settings=settings,
            parameter_set=parameter_set,
            required_extension=spec.required_extension,
            unsupported=spec.unsupported,
            origin=origin,
        )
        paths = {
            role: ctx.out / PETAB_DIR / PROBLEM_DIRS[role] / YAML_FILE
            for role in exporters
        }
    else:
        exporter = PetabExporter(
            problem,
            settings=settings,
            parameter_set=parameter_set,
            required_extension=spec.required_extension,
            unsupported=spec.unsupported,
        )
        exporters = {"fit": exporter}
        paths = {"fit": exporter.write(ctx.out / PETAB_DIR, origin=origin)}
    return {
        "problems": {
            role: path.resolve().relative_to(out).as_posix()
            for role, path in paths.items()
        },
        "readmes": {
            role: (path.parent / README_FILE).resolve().relative_to(out).as_posix()
            for role, path in paths.items()
        },
        "gaps": {
            role: [gap.id for gap in exporter.gaps]
            for role, exporter in exporters.items()
        },
        "skipped": {
            role: {gap: len(names) for gap, names in exporter.skipped.items()}
            for role, exporter in exporters.items()
        },
    }


#: the fit of a problem, split into blocks of repeats
FIT: Kind[FitSpec] = Kind(
    name="fit",
    spec=FitSpec,
    run=_run_fit,
    plan=_plan_fit,
    compute_unit=_compute_fit_unit,
    merge=_merge_fit,
    cost_setting="subset",
    description="Fit of a project, split into its repeats",
)

#: the profile likelihoods of a fit, one unit per parameter
IDENTIFIABILITY: Kind[IdentifiabilitySpec] = Kind(
    name="identifiability",
    spec=IdentifiabilitySpec,
    run=_run_identifiability,
    plan=_plan_identifiability,
    compute_unit=_compute_identifiability_unit,
    merge=_merge_identifiability,
    inputs=("fit",),
    cost_setting="subset",
    description="Profile likelihoods of a fit, a parameter per unit",
)

#: the Fisher information of a fit, one jacobian in one process
FISHER: Kind[FisherSpec] = Kind(
    name="fisher",
    spec=FisherSpec,
    run=_run_fisher,
    plan=_plan_fisher,
    inputs=("fit",),
    uses_cores=False,
    description="Fisher information of a fit",
)

#: the report of the records of a fit
REPORT: Kind[ReportSpec] = Kind(
    name="report",
    spec=ReportSpec,
    run=_run_report,
    inputs=("fit",),
    uses_cores=False,
    description="HTML report of a fit with its profiles and metrics",
)

#: the PEtab v2 problem of a fit problem
PETAB: Kind[PetabSpec] = Kind(
    name="petab",
    spec=PetabSpec,
    run=_run_petab,
    inputs=("fit",),
    uses_cores=False,
    description="PEtab v2 training and validation problem of a fit",
)

#: the adoption of a finished fit
ADOPT: Kind[AdoptSpec] = Kind(
    name="adopt",
    spec=AdoptSpec,
    run=_run_adopt,
    inputs=("fit",),
    uses_cores=False,
    description="Adopt a fit as a record of the project",
)

for _kind in (FIT, IDENTIFIABILITY, FISHER, REPORT, PETAB, ADOPT):
    register(_kind)
