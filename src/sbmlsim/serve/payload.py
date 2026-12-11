"""The bodies of the HTTP API: what a request may ask for and what it answers.

A request of a simulation is a `SimulateRequest`: the value of every knob a
reader set and the points of every knob a grid runs over. The limits of
`sbmlsim.panel` are the bounds of its fields and of its validator, so a request
over them is refused where it is read, before a handler runs and before a model
is loaded: at most `MAX_KNOBS` values and `MAX_KNOBS` axes, at least one and at
most `MAX_GRID` points per axis and at most `MAX_GRID` points in all. A knob id
the panel does not declare is refused by
`sbmlsim.serve.runner.PanelRunner.run`, which knows the panel, and is a 422 as
well.

The answer is a `SimulateResponse`, the `PanelResult` of that run with its
`spec_hash`, which identifies the resolved request, its `Provenance` and its
`Status`. Every response body carries the `contract` of the payloads
(`sbmlsim.panel.CONTRACT`), so a renderer reads one version of them.

JSON has no `NaN`: a point which did not integrate is `null` in the curves and
its flat index is in `Status.failed`, which is where a renderer reads it.

A run of a population panel is a `PopulationRequest`: the values of its
knobs, `null` for an optional knob which is unknown, and one value of its
scan. Its answer is a `PopulationResponse` of the contract
`sbmlsim.panel.POPULATION_RESULT_CONTRACT`, the scalars and the draws of every
patient, a value which is not finite `null`, and a `PopulationStatus`.

The study data behind the curves is a `PanelDataResponse` of the `PanelSeries`
of `sbmlsim.serve.data`, which carries the contract `DATA_CONTRACT` of its own:
the series are no part of the declaration of a panel and a renderer which draws
them reads their version.

The app of a model is an `AppResponse` of the `sbmlsim.panel.App` its project
declares, the contract `sbmlsim.panel.APP_CONTRACT`: the pages of its panels,
which a shell places. Its shape is the one `sbmlsim.panel.app_payload` writes,
which it reads back field by field (`AppResponse.of`), so the payload is the
one source of the contract and this body is its schema. Next to it the body
carries what the service derives from the panels of each page and is no part of
the declaration: the knobs the panels of a page share and the ones a scenario
of the page sets (`shared`, see `sbmlsim.serve.runner.ModelEntry.shared`),
which a shell shows one control of,
and the title and the subtitle of every panel of a page (`heads`), which a
shell reserves the head of each card for before the panel has read its own
declaration, so a card does not move when it does.

The simulation experiments of a model are not awaited but submitted
(`sbmlsim.serve.jobs`): an `ExperimentsRequest` names the groups and the
experiment classes which run, at most `MAX_EXPERIMENTS` of them, and the
answer is the `JobResponse` of the job which was created, which a caller
follows by its id until it is `done` or `failed` and which carries the figures
of a finished one.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Annotated, Any, Final, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidatorFunctionWrapHandler,
    WrapValidator,
    model_validator,
)

from sbmlsim.panel import (
    APP_CONTRACT,
    CONTRACT,
    LIVE_CONTRACT,
    MAX_DRAWS,
    MAX_GRID,
    MAX_KNOBS,
    POPULATION_RESULT_CONTRACT,
    MapPanel,
    Panel,
    PopulationPanel,
    app_payload,
)
from sbmlsim.serve.jobs import MAX_EXPERIMENTS, JobStatus

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from sbmlsim.panel import App, PagePart
    from sbmlsim.serve.data import PanelSeries
    from sbmlsim.serve.jobs import Job
    from sbmlsim.serve.population import PopulationResult
    from sbmlsim.serve.runner import GridAxis, PanelBand, PanelResult, SharedKnob

__all__ = [
    "DATA_CONTRACT",
    "MAX_ID",
    "AppPagePayload",
    "AppResponse",
    "AppVariantPayload",
    "BandPayload",
    "ExperimentsRequest",
    "GridAxisPayload",
    "HealthResponse",
    "JobResponse",
    "LiveElementPayload",
    "LiveSimulateResponse",
    "LiveStatus",
    "ModelPayload",
    "ModelsResponse",
    "NoisePayload",
    "PageScanPayload",
    "PanelDataResponse",
    "PanelSummary",
    "PanelsResponse",
    "PopulationRequest",
    "PopulationResponse",
    "PopulationStatus",
    "Provenance",
    "ScenarioPayload",
    "SeriesPayload",
    "SharedKnobPayload",
    "SharedPanelPayload",
    "SimulateRequest",
    "SimulateResponse",
    "Status",
    "UncertaintyPayload",
]

#: the version of the wire contract of the study data of a panel, in the body
#: of every answer of it, see the module
DATA_CONTRACT: Final = "paneldata/1"

#: a body of the API forbids unknown fields and does not change
_CONFIG = ConfigDict(extra="forbid", frozen=True)

#: the longest id a request names, of a knob or a variant: an id of a request
#: is echoed in the message of a 422 which refuses it (`UnknownKnob`,
#: `UnknownVariant`), so a request is no way to make the service answer a large
#: body, and no declaration names a longer one
MAX_ID: Final = 128

#: an id a request names, see `MAX_ID`
type _Id = Annotated[str, Field(max_length=MAX_ID)]


#: the value of one knob, see `SimulateRequest`; `json.loads` reads `NaN` and
#: `Infinity`, which are no value of a knob and are refused at the edge
type _Value = Annotated[float, Field(allow_inf_nan=False)]

#: a count of points of an axis of a grid, as a grid was before it took values
_COUNT: Final = TypeAdapter(Annotated[int, Field(ge=1, le=MAX_GRID)])
#: the values of an axis of a grid, e.g. the values of a scan of a page, as a
#: list of their number, which `_VALUE` reads one by one
_VALUES: Final = TypeAdapter(
    Annotated[list[Any], Field(min_length=1, max_length=MAX_GRID)]
)
#: one value of an axis of a grid
_VALUE: Final = TypeAdapter(Annotated[float, Field(allow_inf_nan=False)])


def _points(value: Any, _handler: ValidatorFunctionWrapHandler) -> int | list[float]:
    """Read the points of one axis of a grid, see `SimulateRequest`.

    A list is the values of the knob and anything else a count, each read by
    validators of its own whose errors are raised as they are, so a body which
    is neither is one error at the knob of the grid (`loc` `["body", "grid",
    "<knob>"]`) and not one per member of the union with the member in its
    place: a count which is no count is the error a grid of a count answered
    before it took values (`int_parsing`, `int_from_float`, `int_type`,
    `greater_than_equal`, `less_than_equal`), and values which are no values
    the error of their list (`too_short`, `too_long`) or of the first value
    which is no number (`float_parsing`, `finite_number`), at the knob as well.

    Args:
        value: the points as the body gives them.
        _handler: the validator of the union, which is not called.

    Returns:
        The count, or the values.

    Raises:
        ValidationError: the error of the count or of the values, which
            pydantic answers at the knob.
    """
    if not isinstance(value, list):
        return _COUNT.validate_python(value)
    return [_VALUE.validate_python(one) for one in _VALUES.validate_python(value)]


#: the points of one axis of a grid, see `SimulateRequest`: a count of points
#: over the knob, or the values of the knob themselves, e.g. the values of a
#: scan of a page (`sbmlsim.panel.PageScan`), read by `_points`
type _Points = Annotated[int | list[float], WrapValidator(_points)]

#: the draws of the uncertainty a request asks for, see `SimulateRequest`
type _Draws = Annotated[int, Field(ge=0, le=MAX_DRAWS)]


class SimulateRequest(BaseModel):
    """The body of a simulation of a panel, see the module.

    Attributes:
        values: the value of a knob by its id, in the unit of the knob, at
            most `MAX_KNOBS` of them, which is the knobs of a request, and
            every one a number; a knob which a request leaves out runs at its
            `default`.
        grid: the points of a knob of the grid by its id, at most `MAX_KNOBS`
            knobs and `MAX_GRID` points in all; a knob of the grid takes no
            value. The points of a knob are a count, whose values are the ones
            `sbmlsim.panel.Knob.values` gives, or the values themselves, each
            a value of the knob and given once, e.g. the values of a scan of a
            page (`sbmlsim.panel.PageScan`), which a panel runs as one grid.
        variant: the variant of the model to simulate (`Project.variants`),
            which an app switches between: the declaration of the panel in
            that variant (`Project.panels_of`) runs on its SBML. Without, the
            declaration of the default variant runs on the variant it
            declares (`PanelSimulation.variant`), the default without.
        draws: the draws of the uncertainty of the panel
            (`sbmlsim.panel.PanelUncertainty`) to run next to its curves, the
            first ones of the sample of its model; `0` runs the curves alone,
            and more than the `max_draws` the panel declares is refused rather
            than cut, so a page never states a band it did not get. A panel
            which declares no uncertainty runs no draw whatever it is asked
            for.

    The ids of the knobs and the variant are at most `MAX_ID` characters.
    """

    model_config = _CONFIG

    values: dict[_Id, _Value] = Field(default_factory=dict, max_length=MAX_KNOBS)
    grid: dict[_Id, _Points] = Field(default_factory=dict, max_length=MAX_KNOBS)
    variant: _Id | None = None
    draws: _Draws = 0

    @model_validator(mode="after")
    def _check_grid(self) -> Self:
        """Check the points of the grid against `MAX_GRID`.

        Raises:
            ValueError: naming the points, for a grid of more than `MAX_GRID`
                points, which is the work of one request.
        """
        points = math.prod(
            one if isinstance(one, int) else len(one) for one in self.grid.values()
        )
        if points > MAX_GRID:
            raise ValueError(
                f"The grid of {points} points is over the limit of {MAX_GRID} "
                f"points of a request."
            )
        return self


class GridAxisPayload(BaseModel):
    """An axis of the grid a run covered, the payload of a `GridAxis`.

    Attributes:
        id: the id of the knob of the axis.
        label: the knob as it is shown.
        unit: the unit of the values, the one the knob declares or else the
            unit of its target in the model.
        values: the values of the knob the run covered, in their order.
    """

    model_config = _CONFIG

    id: str
    label: str
    unit: str | None
    values: list[float]

    @classmethod
    def of(cls, axis: GridAxis) -> GridAxisPayload:
        """Get the payload of an axis of a run.

        Args:
            axis: the axis.

        Returns:
            The payload.
        """
        return cls(
            id=axis.id,
            label=axis.label,
            unit=axis.unit,
            values=list(axis.values),
        )


class Provenance(BaseModel):
    """Where the curves of a response come from.

    Attributes:
        model: the id of the model, the one the request named.
        panel: the id of the panel.
        model_sha256: the sha256 of the SBML file which was simulated.
        variant: the name of the SBML which was simulated, the one the
            request asked for, else the one the panel declares, else the
            first variant of the project, which is its default; it is
            resolved, so a response of a simulation always names one.
        engine: the engine which integrated, `"core"`.
        sbmlsim: the version of sbmlsim which ran the simulation.
        seconds: the seconds the run took in the service.
        created: when the run finished, an ISO 8601 timestamp in UTC.
    """

    # `model_sha256` is a field and no namespace of pydantic
    model_config = ConfigDict(extra="forbid", frozen=True, protected_namespaces=())

    model: str
    panel: str
    model_sha256: str
    variant: str
    engine: str
    sbmlsim: str
    seconds: float
    created: str


class Status(BaseModel):
    """The outcome of a run of a panel, see `sbmlsim.serve.runner.PanelResult`.

    Attributes:
        ok: whether every point of the grid integrated.
        points: the points of the grid, one for a run without a grid.
        failed: the flat indices in C order of the points which did not
            integrate, whose values are `null`.
    """

    model_config = _CONFIG

    ok: bool
    points: int
    failed: list[int]


class BandPayload(BaseModel):
    """The band of one curve of one point of the grid, the payload of a `CurveBand`.

    Attributes:
        low: the lower end of the band at every output time, `null` at a time
            at which no draw integrated.
        high: the upper end, as `low`.
    """

    model_config = _CONFIG

    low: list[float | None]
    high: list[float | None]


class NoisePayload(BaseModel):
    """The fitted noise of the observations of a curve, see `ObservationNoise`.

    Attributes:
        kind: the kind of the error model, `additive`, `proportional`,
            `combined` or `log`.
        a: the additive SD, in the unit of the curve.
        b: the proportional SD.
        s: the SD of the logarithm.
        group: the id of the error group of the observable of the curve.
        fit: the id of the fit which estimated it.
    """

    model_config = _CONFIG

    kind: str
    a: float
    b: float
    s: float
    group: str
    fit: str


class UncertaintyPayload(BaseModel):
    """The band of the draws of a simulation, the payload of a `PanelBand`.

    Attributes:
        draws: the draws the band is the percentiles of, the first ones of the
            sample of the model.
        fit: the fit the uncertainty of the parameters comes from, empty for a
            model whose uncertainties carry no name.
        level: the level of the band, the one the panel declares.
        band: the band of every curve, one per point of the grid in C order,
            as the rows of `SimulateResponse.curves` are.
        curves: the curve of every draw, a row per draw in the order of the
            sample, for a request of one point alone, where their size is
            bounded; `null` for a request over a grid, where the band travels
            alone, since the draws of every point of it would be the rows of
            the grid over again.
        failed: the flat indices in C order of the draws which did not
            integrate, over the points of the grid and their draws, and which
            are no member of the percentiles.
        noise: the fitted noise of the observations of every curve whose
            observable has an error model of an adopted fit; empty without.
        prediction: the prediction band of the observations of every curve of
            `noise`, one per point of the grid in C order as `band`: the
            quantiles of the level of the mixture of its noise over the draws.
    """

    model_config = _CONFIG

    draws: int
    fit: str
    level: float
    band: dict[str, list[BandPayload]]
    curves: dict[str, list[list[float | None]]] | None
    failed: list[int]
    noise: dict[str, NoisePayload]
    prediction: dict[str, list[BandPayload]]

    @classmethod
    def of(cls, band: PanelBand) -> UncertaintyPayload:
        """Get the payload of the band of a run.

        Args:
            band: the band of the result of the run.

        Returns:
            The payload, the values which are not finite as `null`.
        """
        return cls(
            draws=band.draws,
            fit=band.fit,
            level=band.level,
            band={
                name: [
                    BandPayload(
                        low=_finite(list(one.low)), high=_finite(list(one.high))
                    )
                    for one in points
                ]
                for name, points in band.band.items()
            },
            curves=(
                None
                if band.curves is None
                else {
                    name: [_finite(row) for row in rows]
                    for name, rows in band.curves.items()
                }
            ),
            failed=list(band.failed),
            noise={
                name: NoisePayload(**noise.to_dict())
                for name, noise in band.noise.items()
            },
            prediction={
                name: [
                    BandPayload(
                        low=_finite(list(one.low)), high=_finite(list(one.high))
                    )
                    for one in points
                ]
                for name, points in band.prediction.items()
            },
        )


class SimulateResponse(BaseModel):
    """The answer of a simulation of a panel, see the module.

    Attributes:
        contract: the version of the payloads, `sbmlsim.panel.CONTRACT`.
        spec_hash: the sha256 of the canonical JSON of the resolved request,
            which identifies what was simulated.
        x: the output times, in the unit `units["x"]` names.
        dims: the axes of the grid, empty for a run of one point.
        curves: the values of every declared curve, a row per point of the
            grid in C order; a value which is not finite is `null`.
        units: the unit of every curve and, under `"x"`, of the x, `null`
            for values which carry none. They correspond to the `unit` and the
            `x_unit` of the series of `paneldata/1` of the same panel, which
            are `null` for no unit as well, so the two sides of an axis state
            one unit.
        provenance: where the curves come from.
        status: the outcome of the run.
        uncertainty: the band of the draws a request asked for, `null` for one
            which asked for none, see `UncertaintyPayload`.
    """

    model_config = _CONFIG

    contract: str = CONTRACT
    spec_hash: str
    x: list[float]
    dims: list[GridAxisPayload]
    curves: dict[str, list[list[float | None]]]
    units: dict[str, str | None]
    provenance: Provenance
    status: Status
    uncertainty: UncertaintyPayload | None = None

    @classmethod
    def of(
        cls, result: PanelResult, *, spec_hash: str, provenance: Provenance
    ) -> SimulateResponse:
        """Get the payload of the result of a run.

        Args:
            result: the result of the run.
            spec_hash: the hash of the resolved request.
            provenance: where the curves come from.

        Returns:
            The response, the values which are not finite as `null`.
        """
        points = math.prod(len(axis.values) for axis in result.dims)
        return cls(
            spec_hash=spec_hash,
            x=list(result.x),
            dims=[GridAxisPayload.of(axis) for axis in result.dims],
            curves={
                name: [_finite(row) for row in rows]
                for name, rows in result.curves.items()
            },
            units=dict(result.units),
            provenance=provenance,
            status=Status(
                ok=not result.failed,
                points=points,
                failed=list(result.failed),
            ),
            uncertainty=(
                None
                if result.uncertainty is None
                else UncertaintyPayload.of(result.uncertainty)
            ),
        )


class LiveElementPayload(BaseModel):
    """The curve of a bound element of a live figure, see `LiveSimulateResponse`.

    Attributes:
        simulation: the key of the simulation which drew it, `null` for a
            curve of points (`sbmlsim.panel.LiveBinding.points`).
        points: the keys of the simulations which drew the points of a curve
            of points, in the order of its points; `null` for a curve over the
            rows of one simulation.
        x: the x of the curve, the output times of its simulation in the
            unit `x_unit`, or its formula evaluated on the rows of the run,
            which replace the `x` of the element; of a curve of points one
            value per point, `null` for a point whose run failed or has no row
            of its time.
        y: the y of the curve, which replace the `y` of the element; a value
            which is not finite is `null`.
        x_unit: the unit of the x, the one of the x axis of the element,
            `null` for none.
        unit: the unit of the y, the one of the y axis of the element, `null`
            for none.
        yerr: the error of the y, of a binding of one
            (`sbmlsim.panel.LiveBinding.yerr`), in the unit of the y; `null`
            without one.
    """

    model_config = _CONFIG

    simulation: str | None
    points: list[str] | None = None
    x: list[float | None]
    y: list[float | None]
    x_unit: str | None
    unit: str | None
    yerr: list[float | None] | None = None


class LiveStatus(BaseModel):
    """The outcome of a run of a live figure.

    Attributes:
        ok: whether every simulation integrated.
        simulations: the simulations which ran.
        failed: the keys of the simulations which did not integrate, whose
            curves are `null`.
    """

    model_config = _CONFIG

    ok: bool
    simulations: int
    failed: list[str]


class LiveSimulateResponse(BaseModel):
    """The answer of a simulation of a live figure, see the module.

    Attributes:
        contract: the version of the payloads, `sbmlsim.panel.LIVE_CONTRACT`.
        spec_hash: the sha256 of the canonical JSON of the resolved request.
        elements: the curve of every bound element by the id of the element
            in the spec of the figure, which a renderer writes into the spec
            and draws again.
        provenance: where the curves come from; its `panel` is the id of the
            figure.
        status: the outcome of the run.
    """

    model_config = _CONFIG

    contract: str = LIVE_CONTRACT
    spec_hash: str
    elements: dict[str, LiveElementPayload]
    provenance: Provenance
    status: LiveStatus


class PopulationRequest(BaseModel):
    """The body of a run of a population panel at one value of its scan.

    A request is one value of the scan (`sbmlsim.panel.PanelScanAxis`), so a
    page asks for each of its values on its own and draws the ones which have
    answered, and one request never holds a thread of the server for the
    whole scan.

    Attributes:
        values: the value of a knob by its id, in the unit of the knob, at
            most `MAX_KNOBS` of them and every one a number or `null`. `null`
            is an optional knob which is unknown
            (`sbmlsim.panel.Knob.optional`), whose flag a formula of the
            population reads; an optional knob which a request leaves out is
            unknown as well, and a knob which is not optional and is left out
            runs at its `default`. The knob of the scan takes no value.
        scan: the value of the knob of the scan, one of the values of the
            scan of the panel.
        variant: the variant of the model to simulate, as the `variant` of a
            `SimulateRequest`.

    The ids of the knobs and the variant are at most `MAX_ID` characters.
    """

    model_config = _CONFIG

    values: dict[_Id, _Value | None] = Field(default_factory=dict, max_length=MAX_KNOBS)
    scan: _Value
    variant: _Id | None = None


class PopulationStatus(BaseModel):
    """The outcome of a run of a population panel.

    Attributes:
        ok: whether every patient integrated.
        patients: the patients of the run, the `n` of the population.
        failed: the indices of the patients which did not integrate, whose
            scalars and draws are `null`.
    """

    model_config = _CONFIG

    ok: bool
    patients: int
    failed: list[int]


class PopulationResponse(BaseModel):
    """The answer of a run of a population panel, the contract `populationresult/1`.

    A scalar or a draw of a patient which is not finite is `null`: every one
    of a patient in `status.failed`, and a scalar of a patient which
    integrated whose reduction is undefined, e.g. the slope of a loglinear
    window without positive values, so `null` alone never means that a
    patient failed.

    Attributes:
        contract: the version of the payload,
            `sbmlsim.panel.POPULATION_RESULT_CONTRACT`.
        spec_hash: the sha256 of the canonical JSON of the resolved request,
            which identifies what was simulated.
        scan: the value of the knob of the scan.
        scalars: the value of every patient by the id of the scalar, in the
            unit `units` names.
        draws: the drawn value of every patient by the name of the draw.
        units: the unit of every scalar by its id, `null` for a scalar which
            carries none.
        provenance: where the values come from; its `panel` is the id of the
            population panel and its `model_sha256` the sha256 of the
            population SBML which ran
            (`sbmlsim.serve.population.population_sbml`).
        status: the outcome of the run.
    """

    model_config = _CONFIG

    contract: str = POPULATION_RESULT_CONTRACT
    spec_hash: str
    scan: float
    scalars: dict[str, list[float | None]]
    draws: dict[str, list[float | None]]
    units: dict[str, str | None]
    provenance: Provenance
    status: PopulationStatus

    @classmethod
    def of(
        cls, result: PopulationResult, *, spec_hash: str, provenance: Provenance
    ) -> PopulationResponse:
        """Get the payload of the result of a run of a population.

        Args:
            result: the result of the run.
            spec_hash: the hash of the resolved request.
            provenance: where the values come from.

        Returns:
            The response, the values which are not finite as `null`.
        """
        return cls(
            spec_hash=spec_hash,
            scan=result.scan,
            scalars={
                name: _finite([float(value) for value in values])
                for name, values in result.scalars.items()
            },
            draws={
                name: _finite([float(value) for value in values])
                for name, values in result.draws.items()
            },
            units={name: unit.text or None for name, unit in result.units.items()},
            provenance=provenance,
            status=PopulationStatus(
                ok=not result.failed,
                patients=result.patients,
                failed=list(result.failed),
            ),
        )


class SeriesPayload(BaseModel):
    """One series of the study data of a panel, the payload of a `PanelSeries`.

    Attributes:
        id: the id of the series, the one of its declaration, which names the
            curve it belongs under (`sbmlsim.panel.PanelData.curve`).
        label: the series as it is shown, e.g. the study it comes from.
        x: the times of the points, in the unit `x_unit` names, which is the
            unit of the x of a simulation of the same panel.
        y: the values of the points, in the unit `unit` names.
        yerr: the error of every value, `null` for a point without one, and
            `null` for a series without a column of the error.
        x_unit: the unit of the times, `null` for times without one, i.e. a
            model whose time has no unit and a dataset whose time column has
            none either.
        unit: the unit of the values, the one of the curve the series belongs
            under, which is the unit a simulation of the panel delivers that
            curve in; `null` for a curve which carries no unit and for a
            series which is delivered in the unit of its dataset and whose
            column has none.
        count: the number of subjects behind every point, `null` for a dataset
            which does not carry them.
    """

    model_config = _CONFIG

    id: str
    label: str
    x: list[float]
    y: list[float]
    yerr: list[float | None] | None
    x_unit: str | None
    unit: str | None
    count: list[int] | None

    @classmethod
    def of(cls, series: PanelSeries) -> SeriesPayload:
        """Get the payload of a series of the study data.

        Args:
            series: the series.

        Returns:
            The payload; a series carries no value which is not finite, see
            `sbmlsim.serve.data`.
        """
        return cls(
            id=series.id,
            label=series.label,
            x=list(series.x),
            y=list(series.y),
            yerr=None if series.yerr is None else list(series.yerr),
            x_unit=series.x_unit,
            unit=series.unit,
            count=None if series.count is None else list(series.count),
        )


class PanelDataResponse(BaseModel):
    """The study data behind the curves of a panel, see the module.

    Attributes:
        contract: the version of the payloads of the data, `DATA_CONTRACT`.
        series: the series the panel declares, in its order; none for a panel
            without study data.
    """

    model_config = _CONFIG

    contract: str = DATA_CONTRACT
    series: list[SeriesPayload]


class ModelPayload(BaseModel):
    """A model the service serves.

    Attributes:
        id: the id of the model, the one a request names.
        title: the model as it is shown.
    """

    model_config = _CONFIG

    id: str
    title: str


class ModelsResponse(BaseModel):
    """The models the service serves, in the order they are served.

    Attributes:
        contract: the version of the payloads, `sbmlsim.panel.CONTRACT`.
        models: the models.
    """

    model_config = _CONFIG

    contract: str = CONTRACT
    models: list[ModelPayload]


class PanelSummary(BaseModel):
    """A panel of a model as it is listed, without its knobs and curves.

    It is the `PanelSummary` of the contract of sbmlsim-web as well, the one
    name of the body on both sides.

    Attributes:
        id: the id of the panel, the one a request names.
        title: the title of the panel.
        subtitle: the question the panel answers.
        kind: what the id names: `panel`, whose declaration a shell asks for
            with `GET /api/models/{model}/panels/{id}`, `map`, a map panel of
            `GET .../maps/{id}`, `figure`, a live figure of
            `GET .../figures/{id}`, or `population`, a population panel of
            `GET .../populations/{id}`.
        columns: the columns of plots of a live figure
            (`sbmlsim.panel.LiveFigure.columns`), so a shell gives a figure of
            several columns a row of its own at its first paint, before it
            reads the declaration; `None` for the head of a panel, a map
            panel and a population panel.
    """

    model_config = _CONFIG

    id: str
    title: str
    subtitle: str
    kind: Literal["panel", "map", "figure", "population"] = "panel"
    columns: int | None = Field(default=None, ge=1)

    @classmethod
    def of(cls, part: PagePart, columns: int | None = None) -> PanelSummary:
        """Get the summary of a panel, a map panel, a live figure or a population panel.

        Args:
            part: the declaration of the panel, the map panel, the live
                figure (`sbmlsim.panel.ExperimentFigure`) or the population
                panel.
            columns: the columns of plots of the derived live figure
                (`sbmlsim.panel.LiveFigure.columns`), which the head of a live
                figure carries; ignored for a panel, a map panel and a
                population panel.

        Returns:
            The summary.
        """
        if isinstance(part, Panel | MapPanel | PopulationPanel):
            kind: Literal["panel", "map", "population"] = (
                "panel"
                if isinstance(part, Panel)
                else "map"
                if isinstance(part, MapPanel)
                else "population"
            )
            return cls(id=part.id, title=part.title, subtitle=part.subtitle, kind=kind)
        return cls(
            id=part.id,
            title=part.title,
            subtitle=part.subtitle,
            kind="figure",
            columns=columns,
        )


class PanelsResponse(BaseModel):
    """The panels a model declares, in the order it declares them.

    Attributes:
        contract: the version of the payloads, `sbmlsim.panel.CONTRACT`.
        model: the id of the model.
        panels: the panels, see `PanelSummary`; the declaration of one is
            `sbmlsim.panel.panel_payload`.
    """

    model_config = _CONFIG

    contract: str = CONTRACT
    model: str
    panels: list[PanelSummary]


class ScenarioPayload(BaseModel):
    """A named state of the knobs of a page, see `AppPagePayload`.

    Attributes:
        id: the id of the scenario, distinct within its page.
        label: the scenario as it is shown.
        values: the value of every knob the scenario sets, by the id of the
            knob, in the unit of the knob; every one a knob of `shared` of
            its page, which a shell sets all at once.
    """

    model_config = _CONFIG

    id: str
    label: str
    values: dict[str, float]


class AppFigurePayload(BaseModel):
    """The figure of the app of a model, see `AppResponse`.

    Attributes:
        svg: the drawing as inline svg text.
        title: the figure as it is shown.
        credit: the source of the drawing, empty without.
        panels: the panel ids a click selects, by the key path of the part of
            the drawing; an empty list for a decoration.
        knobs: the knob ids a click opens, by the key path of the region,
            see `sbmlsim.panel.AppFigure.knobs`; every one a knob of `shared`
            of a page which shows the figure.
        values: the knob id whose value is printed beside a region, by its key
            path, a knob of `shared` of a page which shows the figure.
    """

    model_config = _CONFIG

    svg: str
    title: str
    credit: str = ""
    panels: dict[str, list[str]]
    knobs: dict[str, list[str]] = Field(default_factory=dict)
    values: dict[str, str] = Field(default_factory=dict)


class PageScanPayload(BaseModel):
    """A knob of a page a reader may scan, see `AppPagePayload`.

    Attributes:
        knob: the id of the knob, a knob of `shared` of its page.
        values: the values of the scan, in the unit of the knob and in the
            order their curves are drawn: the ones the scan declares or the
            ones it resolves to from its knob, its stops or a count of points
            over its range (`sbmlsim.panel.PageScan.resolved`), so a shell
            reads the values and never the rule which gave them.
        on: whether the page opens with the scan on.
    """

    model_config = _CONFIG

    knob: str
    values: list[float] = Field(min_length=2)
    on: bool = False


class AppPagePayload(BaseModel):
    """One page of the app of a model, see `AppResponse`.

    Attributes:
        id: the id of the page, the one a link of the app names.
        title: the page as it is shown, its entry in the navigation.
        panels: the ids of the panels of the page, in the order they are
            shown; every one a panel the model declares, which a shell asks
            for with `GET /api/models/{model}/panels/{panel}`.
        scenarios: the named states of the knobs of the page a reader picks
            from, in the order they are shown; none for a page without.
        size: the size of the panels of the page, `regular` or `small`.
        figure: whether the page shows the figure of the app.
        shown: the panels of the page shown from the start, a subset of
            `panels`; none means a reader picks them from the figure.
        scan: the knobs of the page a reader may scan, with the values each
            runs over; an empty list for a page without a scan, see
            `sbmlsim.panel.AppPage.scan`.
        controls: where the page draws the controls of the knobs of the
            regions of the figure, `both` (the regions and a card beside the
            drawing), `figure` (the regions alone) or `knobs` (the card
            alone), see `sbmlsim.panel.AppPage.controls`; a reader of `app/1`
            which predates it ignores it, and a shell reads its absence as
            `both`.
    """

    model_config = _CONFIG

    id: str
    title: str
    panels: list[str]
    scenarios: list[ScenarioPayload]
    size: Literal["regular", "small"]
    figure: bool = False
    shown: list[str] = Field(default_factory=list)
    scan: list[PageScanPayload] = Field(default_factory=list)
    controls: Literal["both", "figure", "knobs"] = "both"


class AppVariantPayload(BaseModel):
    """One variant of the model of an app, see `AppResponse`.

    Attributes:
        id: the id of the variant, a variant of the model.
        label: the variant as it is shown.
        scenarios: the scenarios this variant declares for a page of the app,
            by the id of the page, which replace the ones of that page in it
            (`sbmlsim.panel.AppVariant.scenarios`); a page without an entry
            keeps its own, and the pages of the body already carry the
            scenarios of the variant the app answers, so a shell reads these
            only to show what another variant offers (#524).
    """

    model_config = _CONFIG

    id: str
    label: str
    scenarios: dict[str, list[ScenarioPayload]] = Field(default_factory=dict)


class SharedPanelPayload(BaseModel):
    """A panel a shared knob of a page sets, see `SharedKnobPayload`.

    Attributes:
        id: the id of the panel, one of the panels of the page.
        title: the title of the panel, which names it to a reader of the
            control which sets it.
    """

    model_config = _CONFIG

    id: str
    title: str


class SharedKnobPayload(BaseModel):
    """A knob the shell of a page owns, see `AppResponse`.

    It is a knob more than one panel of the page declares, or one a scenario
    of the page sets, which the shell owns even when one panel declares it,
    since it sets it, see `sbmlsim.serve.runner.ModelEntry.shared`.

    Attributes:
        knob: its declaration, an item of the `axes` of the declaration of
            every panel which declares it (`sbmlsim.panel.panel_payload`),
            which those panels declare alike.
        panels: the panels of the page which declare it, in the order the
            page shows them, at least one.
    """

    model_config = _CONFIG

    knob: dict[str, Any]
    panels: list[SharedPanelPayload] = Field(min_length=1)

    @classmethod
    def of(cls, shared: SharedKnob) -> SharedKnobPayload:
        """Get the payload of a shared knob.

        Args:
            shared: the knob and the panels which declare it.

        Returns:
            The payload.
        """
        return cls(
            knob=shared.knob.model_dump(mode="json"),
            panels=[
                SharedPanelPayload(id=panel.id, title=panel.title)
                for panel in shared.panels
            ],
        )


class AppResponse(BaseModel):
    """The app of a model: the pages of its panels, see the module.

    Attributes:
        contract: the version of the payloads of the app,
            `sbmlsim.panel.APP_CONTRACT`.
        title: the title of the app, the model as it is shown.
        subtitle: what the model is, shown below the title.
        pages: the pages of the app, in the order they are shown.
        variants: the variants of the model a reader switches between, in the
            order they are shown; none for an app of the default variant
            alone.
        citation: the citation of the model, shown in the provenance footer.
        doi: the DOI of the model, shown in that footer.
        licenses: the licenses of the model and its data, shown in that
            footer.
        shared: the knobs the shell of a page owns, by the id of the page,
            each in the order the first panel which declares one lists them:
            the knobs the panels of the page share and the knobs a scenario
            of the page sets; every page has an entry, empty for a page whose
            panels share none and which has no scenario. They are derived
            from the panels by the service and are no part of the declaration
            of the app.
        heads: the panels of a page with their titles and subtitles, by the id
            of the page, in the order the page shows them; every page has an
            entry. They are the heads of the declarations of the panels, which
            a shell lays the head of each card out with before the panel has
            read its declaration, and are no part of the declaration of the
            app either; the head of a live figure carries the columns of its
            plots (`PanelSummary.columns`), so a card is as wide as its figure
            at the first paint.
        figure: the figure a reader clicks to pick panels, none for an app
            without.
        variant: the id of the variant of the model the app answers, whose
            panels its shared knobs and its heads are worked out of: the
            variant a request names with `?variant=`, else the default variant
            of the project, which a request without one is answered with. A
            shell which reads the app knows by it which variant it holds, and
            refuses an answer of another one than it asked for.
        information_figure: the static figure of the information view as a
            data URL of its SVG (`data:image/svg+xml;base64,...`), which a
            shell shows as an image, `None` for an app without one
            (`sbmlsim.panel.App.information_figure`, whose declaration is the
            path of the file, read by
            `sbmlsim.serve.runner.ModelEntry.information_figure`). An image
            runs no script and loads nothing, so the drawing of a file needs
            no sanitizer; an inline SVG of a page would run its scripts and
            handlers. sbmlsim-web shows it from 0.11.0 on and a shell of
            before, which validates the fields it reads, ignores it;
            `sbmlsim.panel.app_from_payload` of an older sbmlsim refuses a
            payload with it (`extra="forbid"`). The key is the one of the
            declaration, whose value is the path of the file, see "The
            contracts" of `docs/serve.md`.
    """

    model_config = _CONFIG

    contract: str = APP_CONTRACT
    title: str
    subtitle: str
    pages: list[AppPagePayload]
    variants: list[AppVariantPayload]
    citation: str
    doi: str
    licenses: list[str]
    figure: AppFigurePayload | None = None
    information_figure: str | None
    shared: dict[str, list[SharedKnobPayload]]
    heads: dict[str, list[PanelSummary]]
    variant: str

    @classmethod
    def of(
        cls,
        app: App,
        shared: Mapping[str, Sequence[SharedKnob]],
        pages: Mapping[str, Sequence[PagePart]],
        variant: str,
        information_figure: str | None,
        columns: Mapping[str, int],
    ) -> AppResponse:
        """Get the payload of the app of a model.

        The body is read from `sbmlsim.panel.app_payload`, the one place the
        contract of the app is written, and this model is its schema: a field
        which the two do not share is refused here (`extra="forbid"`), so the
        document of the API cannot drift from the payload. The shared knobs
        and the heads of the panels are added to it, which the payload of the
        declaration does not carry.

        The scenarios of a page are the ones of the variant the app answers
        (`sbmlsim.panel.App.scenarios_of`), so a shell reads the scenarios of
        the build it holds and needs to know nothing of the variants (#524).

        Args:
            app: the app the project of the model declares.
            shared: the knobs the panels of each page share, by the id of the
                page, see `sbmlsim.serve.runner.ModelEntry.shared`.
            pages: the panels of each page, by the id of the page, see
                `sbmlsim.serve.runner.ModelEntry.pages`.
            variant: the id of the variant the app answers, the default one
                of the project for a request without one.
            information_figure: the data URL of the information figure of the
                app, `None` for an app without one, see
                `sbmlsim.serve.runner.ModelEntry.information_figure`.
            columns: the columns of plots of every live figure of the pages
                by its id, see `sbmlsim.serve.runner.ModelEntry.columns`,
                which the head of the figure carries.

        Returns:
            The response.

        Raises:
            ValueError: for an app which declares an information figure
                without its data URL, or a data URL without the declaration.
        """
        if (app.information_figure is None) != (information_figure is None):
            raise ValueError(
                f"The app '{app.title}' declares the information figure "
                f"{app.information_figure!r}, which its response carries "
                f"{'not' if information_figure is None else 'without it'}."
            )
        # the scenarios of the variant the app answers, which the pages of
        # the body carry in place of their own (#524)
        scenarios = app.scenarios_of(variant)
        body = app_payload(app)
        body["pages"] = [
            {**page, "scenarios": [one.model_dump(mode="json") for one in declared]}
            for page, declared in zip(
                body["pages"],
                (scenarios[page.id] for page in app.pages),
                strict=True,
            )
        ]
        # the scans of a page with the values they run in this variant, worked
        # out of the declaration of their knob, which is a knob the shell of
        # the page owns (`sbmlsim.serve.runner.ModelEntry.shared`)
        for page, payload in zip(app.pages, body["pages"], strict=True):
            if page.scan:
                knobs = {one.knob.id: one.knob for one in shared.get(page.id, ())}
                resolved = [scan.resolved(knobs[scan.knob]) for scan in page.scan]
                payload["scan"] = [
                    PageScanPayload(
                        knob=one.knob, values=list(one.values), on=one.on
                    ).model_dump(mode="json")
                    for one in resolved
                ]
        knobs = {
            page.id: [SharedKnobPayload.of(one) for one in shared.get(page.id, ())]
            for page in app.pages
        }
        heads = {
            page.id: [
                PanelSummary.of(part, columns.get(part.id))
                for part in pages.get(page.id, ())
            ]
            for page in app.pages
        }
        return cls.model_validate(
            {
                **body,
                "information_figure": information_figure,
                "shared": knobs,
                "heads": heads,
                "variant": variant,
            }
        )


class ExperimentsRequest(BaseModel):
    """The body of a submission of the experiments of a model, see the module.

    Attributes:
        experiments: the names of the groups and of the experiment classes
            which run, at least one and at most `MAX_EXPERIMENTS`; the group
            `all` is every experiment of the model. A name the model does not
            have is a 422 and submits nothing, see
            `sbmlsim.serve.jobs.check_experiments`.
    """

    model_config = _CONFIG

    experiments: list[str] = Field(min_length=1, max_length=MAX_EXPERIMENTS)


class JobResponse(BaseModel):
    """One run of the simulation experiments of a model, see the module.

    Attributes:
        contract: the version of the payloads, `sbmlsim.panel.CONTRACT`.
        id: the id of the job, which a caller follows it by.
        model: the id of the model whose experiments run.
        experiments: the names the submission gave, in its order.
        status: `queued`, `running`, `done` or `failed`.
        created: when the job was submitted, an ISO 8601 timestamp in UTC.
        message: why a job failed, empty for every other status; it names no
            path and carries no traceback.
        figures: the figures the job collected, as the paths a request of one
            of them names (`GET /api/jobs/{job_id}/figures/{path}`); a run
            collects them at its end, so a job which is not finished usually
            has none.
    """

    model_config = _CONFIG

    contract: str = CONTRACT
    id: str
    model: str
    experiments: list[str]
    status: JobStatus
    created: str
    message: str
    figures: list[str]

    @classmethod
    def of(cls, job: Job, figures: Sequence[str] = ()) -> JobResponse:
        """Get the payload of a job.

        Args:
            job: the record of the job as it is now.
            figures: the figures it collected, none for a job which is not
                finished.

        Returns:
            The response.
        """
        return cls(
            id=job.id,
            model=job.model,
            experiments=list(job.experiments),
            status=job.status,
            created=job.created,
            message=job.message,
            figures=list(figures),
        )


class HealthResponse(BaseModel):
    """The answer of the health check of the service.

    Attributes:
        status: `"ok"` for a service which is up.
        sbmlsim: the version of sbmlsim which runs the simulations.
        models: the number of models the service serves.
    """

    model_config = _CONFIG

    status: str
    sbmlsim: str
    models: int


def _finite(values: list[float]) -> list[float | None]:
    """Get the values of a row with the ones which are not finite as `None`.

    JSON has no `NaN` and no infinity: a point which did not integrate is
    `NaN` in a `PanelResult` and `null` in a response, as the run layer writes
    them.

    Args:
        values: the values of one row of a curve.

    Returns:
        The values, a value which is not finite as `None`.
    """
    return [value if math.isfinite(value) else None for value in values]
