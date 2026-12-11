"""The HTTP API over the panels of the served models.

`create_app(registry)` is the ASGI application of a `ModelRegistry`: it serves
the declaration of the panels of its models (`sbmlsim.panel.panel_payload`,
the contract `panel/2`), the app of a model, the pages of these panels
(`sbmlsim.panel.app_payload`, the contract `app/1`), the study data behind
their curves (`sbmlsim.serve.data`, the contract `paneldata/1`) and runs their
simulations on one `PanelRunner` with warm models. It serves the map panels
(`sbmlsim.panel.map_payload`, `mappanel/1`, `GET/POST .../maps/{map}`) and
the live figures (`sbmlsim.panel.live_payload`, `livefigure/2`,
`GET/POST .../figures/{figure}`) of a model alike: a map runs as the panel of
its targets and a simulation of a live figure as the panel of its bound
curves, each one state of its knobs, through the run of a panel, its checks
and its cache. It serves the population panels
(`sbmlsim.panel.population_payload`, `populationpanel/1`,
`GET .../populations/{population}`) and runs their patients at one value of
their scan per request (`POST .../populations/{population}/simulate`, the
answer `populationresult/1`), admitted and cached as the run of a panel.

A request names a model id of the registry and a panel id of that model and
nothing else: no project reference, no module and no path reaches the service,
and an id which is not served is a 404 with the message of the registry. The
declaration of a panel may differ by the variant of its model, so the panel,
its study data, the app and a simulation take a variant (the query `variant` of
the routes which read, the field of a `SimulateRequest`), whose declaration
they are, the default variant without; a variant the model does not have is a
422. A request which is over the limits of `sbmlsim.panel` or which names a
knob the panel does not declare is a 422, a failure of the service is a 500 of
one fixed message, logged with its traceback: an error body carries no
traceback, no path and nothing of the configuration of the service.

The route of a simulation is a sync `def`, which the server runs in its thread
pool, and the runner holds the lock of its model while it simulates, so the
event loop keeps answering while a model integrates. The requests of one model
which wait for its lock hold threads of that pool, so the runner admits at most
`sbmlsim.serve.runner.MAX_WAITING` of them at once and refuses the others
before they wait (`ModelBusy`), which is a 503 of `OVERLOADED` with a
`Retry-After` of `RETRY_AFTER` seconds: one model never holds more than that
many threads, so the other models and routes keep answering while it is
saturated.

Every answer of a simulation is kept in the `ResponseCache` of the application
(`sbmlsim.serve.cache`) under its `spec_hash`, which identifies what was
simulated, the versions of sbmlsim and sbmlsim-core which simulate it among it
(`VERSIONS`): the same request is answered with the stored body instead of being
simulated again, so a presentation of many viewers costs one simulation, and
`GET /api/sim/{spec_hash}` serves that body by its hash alone, as immutable
(`CACHE_CONTROL`). A hash which is not stored, whatever its shape, is a 404 of
one fixed message (`NOT_STORED`), so the route tells a caller nothing but
whether it holds the body it asks for.

The simulation experiments of a model are minutes and not seconds, so they are
submitted and not awaited: `POST /api/models/{model}/experiments` answers a
202 with the `Job` the `JobStore` of the application created
(`sbmlsim.serve.jobs`), `GET /api/jobs/{job_id}` is that job as it is now and
`GET /api/jobs/{job_id}/figures/{path}` serves a figure it collected, by a
path of the job and never a path of the host. These routes exist only in an
application created with `experiments=True` (`python -m sbmlsim.serve
--experiments`): a submission is one cheap request which costs minutes of a
core, so a public deployment leaves them off, and an application without them
answers them with the 404 of a route which does not exist and creates no store.

`static` serves a directory under the API, so the local mode delivers the
javascript component of the panels from the origin of the API, and
`allow_origins` lets the named origins talk to it from another one.
"""

from __future__ import annotations

import importlib.metadata
import logging
import math
import re
import shutil
import tempfile
import threading
import time
import uuid
import weakref
from collections.abc import AsyncGenerator, Mapping, Sequence
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Final

import anyio.to_thread
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

import sbmlsim
from sbmlsim.engine import CORE
from sbmlsim.hashing import canonical_json_sha256
from sbmlsim.live import BindingFormula
from sbmlsim.panel import (
    CONTRACT,
    LIVE_CONTRACT,
    POPULATION_RESULT_CONTRACT,
    LiveBinding,
    LiveFigure,
    Panel,
    PopulationPanel,
    live_payload,
    map_payload,
    panel_payload,
    population_payload,
)
from sbmlsim.serve.cache import ResponseCache, encode_response
from sbmlsim.serve.data import panel_data
from sbmlsim.serve.jobs import JobStore, TooManyJobs, UnknownExperiment
from sbmlsim.serve.payload import (
    MAX_ID,
    AppResponse,
    ExperimentsRequest,
    HealthResponse,
    JobResponse,
    LiveElementPayload,
    LiveSimulateResponse,
    LiveStatus,
    ModelPayload,
    ModelsResponse,
    PanelDataResponse,
    PanelsResponse,
    PanelSummary,
    PopulationRequest,
    PopulationResponse,
    Provenance,
    SeriesPayload,
    SimulateRequest,
    SimulateResponse,
)
from sbmlsim.serve.population import population_state
from sbmlsim.serve.runner import (
    DrawsError,
    ModelBusy,
    ModelEntry,
    ModelRegistry,
    PanelResult,
    PanelRunner,
    SeedError,
    UnknownKnob,
    UnknownModel,
    UnknownPanel,
    UnknownVariant,
    X,
    check_app_variant,
    check_draws,
    check_knobs,
    check_values,
)

logger = logging.getLogger(__name__)

__all__ = [
    "BUSY",
    "CACHE_CONTROL",
    "FAILED",
    "JOBS_PREFIX",
    "MAP_NO_DRAWS",
    "NOT_STORED",
    "NO_APP",
    "NO_FIGURE",
    "NO_JOB",
    "ONE_STATE",
    "OVERLOADED",
    "RETRY_AFTER",
    "create_app",
]

#: the body of a failure of the service, which carries nothing of it
FAILED: Final = "The request failed in the service."

#: the body of a request of a model which has as many requests in the runner
#: as it may (`sbmlsim.serve.runner.ModelBusy`), a 503; it names neither the
#: model nor what the service is made of, as `FAILED` does
OVERLOADED: Final = "The service is busy, retry the request shortly."

#: the seconds after which a request answered with `OVERLOADED` is retried, the
#: `Retry-After` of the 503: about one run of a grid of a page
RETRY_AFTER: Final = 2

#: the body of a model which declares no app, see `create_app.app_of`; it
#: names neither the model nor its project, as every error body of the service
NO_APP: Final = "This model declares no app."

#: the body of a hash which is not stored, see `create_app.stored`; a hash of
#: another shape is answered with it as well, so the route is no surface a
#: caller learns anything from but whether it holds the body it asks for
NOT_STORED: Final = "No response is stored under this hash."

#: the caching of a stored response, which is the one answer of its hash: a
#: year is what `max-age` takes at most in practice, `immutable` says that it
#: is never revalidated and `public` lets a proxy of a presentation keep it
CACHE_CONTROL: Final = "public, max-age=31536000, immutable"

#: the body of a job which the service does not hold, see `create_app.job_of`;
#: a job of another application and one of a service which was restarted are
#: answered with it as well, since the jobs are the ones of an application
NO_JOB: Final = "No job is stored under this id."

#: the body of a path which is no figure of a job, see `create_app.figure_of`;
#: a path which leaves the directory of the job is answered with it as well, so
#: the route tells a caller nothing of the files of the host
NO_FIGURE: Final = "This job has no such figure."

#: the body of a submission to a service which runs as many experiments as it
#: keeps in flight, see `create_app.submit_experiments`; it names neither the
#: jobs which run nor what the service is made of
BUSY: Final = "The service runs as many experiments as it can at once."

#: the prefix of the name of the directory of the jobs of an application which
#: was given no store of its own, which it removes when it shuts down, see
#: `create_app` and `_temporary_root`
JOBS_PREFIX: Final = "sbmlsim-jobs-"

#: the versions of the packages whose code decides the numbers of an answer,
#: sbmlsim and the engine of sbmlsim-core, which every `spec_hash` carries:
#: `GET /api/sim/{spec_hash}` serves a body as immutable, so a body of another
#: version, e.g. of a fix of the engine, must have another hash and is never
#: served from a cache of a browser under the hash of the one before it
VERSIONS: Final = {
    "sbmlsim": sbmlsim.__version__,
    "sbmlsim-core": importlib.metadata.version("sbmlsim-core"),
}

#: the shape of a hash of the API, the sha256 of
#: `sbmlsim.hashing.canonical_json_sha256`, checked before anything is looked
#: up, see `create_app.stored`
HASH: Final = re.compile(r"[0-9a-f]{64}")

#: the query `variant` of the routes which read, an id of at most `MAX_ID`
#: characters as the `variant` of a `SimulateRequest`, since it is echoed in the
#: 422 of a variant the model does not have
type _Variant = Annotated[str | None, Query(max_length=MAX_ID)]

#: the title of the application, which its OpenAPI document carries
TITLE: Final = "sbmlsim panels"

#: the body of a request of a grid or of draws of a live figure, which runs one
#: state of its knobs, a 422; a map panel runs a grid since sbmlsim 0.62
ONE_STATE: Final = (
    "A live figure runs one state of its knobs, without a grid and without draws."
)

#: the body of a request of draws of a map panel, which draws no band, a 422; a
#: map panel runs a grid, e.g. the values of a scan of its page, since sbmlsim
#: 0.62
MAP_NO_DRAWS: Final = "A map panel runs no draws of an uncertainty."

#: the errors of an invalid body which are answered, see `create_app.invalid`;
#: a body of many values has an error per value, which would answer a large
#: request with a larger response
MAX_ERRORS: Final = 10


def create_app(
    registry: ModelRegistry,
    *,
    static: Path | None = None,
    allow_origins: Sequence[str] = (),
    experiments: bool = False,
    jobs: JobStore | None = None,
) -> FastAPI:
    """Create the application which serves the panels of a registry.

    The models are the ones of the registry and are loaded when a panel of one
    of them is simulated first, by the one `PanelRunner` of the application,
    which keeps them warm.

    Args:
        registry: the models a request may name, see `ModelRegistry`.
        static: a directory served under the API, e.g. the javascript
            component of the panels and the pages which embed it; none is
            served without.
        allow_origins: the origins which may talk to the API from another
            origin (CORS); without one the API answers its own origin only.
        experiments: serve the routes of the jobs of the simulation
            experiments, see the module; off by default, so an application
            has neither the routes nor a store of jobs unless it is asked for
            them.
        jobs: the store of the runs of the simulation experiments of an
            application with `experiments`, see `sbmlsim.serve.jobs`; without
            one the application creates a store over a temporary directory of
            its own (`_temporary_root`, which is created with the first job)
            and removes that directory when it shuts down, while a store which
            is given it belongs to its caller and is neither closed nor
            removed.

    Returns:
        The application, whose store of the jobs is `app.state.jobs`, `None`
        for an application without `experiments`.

    Raises:
        ValueError: for a store of jobs given to an application without
            `experiments`, which would never run one.
    """
    if jobs is not None and not experiments:
        raise ValueError(
            "A store of jobs is given to an application without the routes of the "
            "experiments; create it with `experiments=True`."
        )
    store: JobStore | None = None
    if experiments:
        store = jobs if jobs is not None else JobStore(_temporary_root())
    #: the store this application created itself, which it alone removes
    owned = store if jobs is None else None
    if owned is not None:
        # the lifespan below is the orderly way out; this one covers a process
        # which ends another way than through the shutdown of its server,
        # where every finalizer runs, and an application which is collected
        # before that, e.g. one which never started a server at all
        weakref.finalize(owned, _remove_jobs, owned.root)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncGenerator[None]:
        """Remove the jobs of an application which created their store itself.

        The worker of the store is stopped first and the job which runs is
        waited for, so the directory is complete and nothing writes into it
        while it is removed. The wait is a thread of its own: it is the length
        of a run of simulation experiments, which must not block the event
        loop of the server while it shuts down.

        Args:
            application: the application, which serves until it shuts down.

        Yields:
            Nothing; what follows the `yield` is the shutdown.
        """
        try:
            yield
        finally:
            if owned is not None:
                await anyio.to_thread.run_sync(owned.close)
                _remove_jobs(owned.root)
                logger.debug("The jobs of the service were removed.")

    app = FastAPI(title=TITLE, version=sbmlsim.__version__, lifespan=lifespan)
    # the store of the jobs of this application, which its routes close over
    app.state.jobs = store
    runner = PanelRunner(registry)
    #: the answers of the simulations of this application alone, see
    #: `sbmlsim.serve.cache`
    cache = ResponseCache()
    #: the study data of every panel which was asked for, by the model, the
    #: variant of the request and the panel, see `data_of`; a declaration and
    #: the data of a project do not change while a service runs, and the keys
    #: are the panels the models declare, so it is bounded by them
    series_of: dict[tuple[str, str | None, str], PanelDataResponse] = {}
    series_lock = threading.Lock()

    def resolved(
        model_id: str, panel_id: str, variant: str | None = None
    ) -> tuple[ModelEntry, Panel, str]:
        """Get the model and the panel a request names, and the hash of its SBML.

        Args:
            model_id: the id of the model.
            panel_id: the id of the panel.
            variant: the variant a request asks for, whose declaration of the
                panel it is and whose SBML is simulated; without, the
                declaration of the default variant, which simulates the
                variant it declares.

        Returns:
            The entry, the panel of the variant and the sha256 of the SBML file
            which is simulated.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a panel the model does not declare, a 404.
            UnknownVariant: for a variant the project does not have.
            HTTPException: a 500 for a model whose panels or whose SBML cannot
                be read, which is a problem of the service and not of the
                request.
        """
        try:
            entry = registry.entry(model_id)
            panel = registry.panel(model_id, panel_id, variant)
            path = entry.project.variant_path(
                panel.simulation.variant if variant is None else variant
            ).resolve()
            return entry, panel, runner.sha256(path)
        except UnknownModel, UnknownPanel, UnknownVariant:
            raise
        except Exception:
            logger.exception(
                "The panel '%s' of the model '%s' cannot be read.", panel_id, model_id
            )
            raise HTTPException(status_code=500, detail=FAILED) from None

    @app.get("/healthz")
    async def healthz() -> HealthResponse:
        """Answer that the service is up, without loading a model."""
        return HealthResponse(
            status="ok",
            sbmlsim=sbmlsim.__version__,
            models=len(registry.ids()),
        )

    @app.get("/api/models")
    async def models() -> ModelsResponse:
        """List the models the service serves, in the order they are served."""
        return ModelsResponse(
            models=[
                ModelPayload(id=entry.id, title=entry.title)
                for entry in (registry.entry(model_id) for model_id in registry.ids())
            ]
        )

    @app.get("/api/models/{model}/app")
    def app_of(model: str, variant: _Variant = None) -> AppResponse:
        """Get the app of a model, the pages of its panels.

        The app is the declaration of the project of the model
        (`sbmlsim.project.Project.app`), and the knobs the shell of each of
        its pages owns and the heads of its panels are derived from the
        panels of the model in a variant (`ModelEntry.shared`,
        `ModelEntry.pages`), which reads the SBML of the variant once: the
        registry of a service did so when it was built (`ModelRegistry.of`),
        and a registry built otherwise does it on the first request, which is
        why the route is a sync `def`. Its pages name the panels a shell then
        asks for, which the registry checked against the panels of every
        variant the app is served in.

        Args:
            model: the id of the model.
            variant: the variant whose panels the knobs and the heads are
                worked out of, one of `ModelEntry.app_variants`; the default
                variant without.

        Returns:
            The app, see `sbmlsim.panel.app_payload`, with the id of the
            variant it answers, the default variant without a query.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownVariant: a 422 for a variant the project does not have or
                the app does not name.
            HTTPException: a 404 of `NO_APP` for a model which declares no
                app, which is a model whose panels are served on their own.
        """
        entry = registry.entry(model)
        declared = entry.project.load_app()
        if declared is None:
            raise HTTPException(status_code=404, detail=NO_APP)
        check_app_variant(entry, variant)
        return AppResponse.of(
            declared,
            entry.shared(variant),
            entry.pages(variant),
            entry.variant_name(variant) or "",
            entry.information_figure(),
            entry.columns(variant),
        )

    @app.get("/api/models/{model}/panels")
    def panels(model: str) -> PanelsResponse:
        """List the panels a model declares, in the order it declares them.

        The panels are the ones of the default variant of the model: the list
        names the panels a model has, while the declaration of one of them in
        another variant is served by `panel_of` with its `variant`. They are
        read from its SBML once, so the route is a sync `def` and reads it in
        the thread pool of the server.

        Args:
            model: the id of the model.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            HTTPException: a 500 for a model whose panels cannot be read.
        """
        try:
            declared = registry.entry(model).project.panels_of()
        except UnknownModel:
            raise
        except Exception:
            logger.exception("The panels of the model '%s' cannot be read.", model)
            raise HTTPException(status_code=500, detail=FAILED) from None
        return PanelsResponse(
            model=model,
            panels=[
                PanelSummary(id=panel.id, title=panel.title, subtitle=panel.subtitle)
                for panel in declared.values()
            ],
        )

    @app.get("/api/models/{model}/panels/{panel}")
    def panel_of(model: str, panel: str, variant: _Variant = None) -> dict[str, Any]:
        """Get the declaration of a panel, the payload of the contract.

        The declaration and the hash of the model are read from the files of
        the model once, so the route is a sync `def` and reads them in the
        thread pool of the server, as `simulate` does.

        Args:
            model: the id of the model.
            panel: the id of the panel.
            variant: the variant whose declaration of the panel it is, see
                `sbmlsim.project.Project.panels_of`; the default variant
                without.

        Returns:
            The payload, see `sbmlsim.panel.panel_payload`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a panel the variant does not declare, a 404.
            UnknownVariant: a 422 for a variant the project does not have.
        """
        _, declaration, _ = resolved(model, panel, variant)
        return panel_payload(declaration)

    @app.get("/api/models/{model}/panels/{panel}/data")
    def data_of(model: str, panel: str, variant: _Variant = None) -> PanelDataResponse:
        """Get the study data behind the curves of a panel.

        The data is read from the data of the project of the model, so the
        route is a sync `def` and reads the files in the thread pool of the
        server, as `panel_of` does. It is read and converted once per model,
        variant and panel and kept by the application, since neither the
        declaration nor the data of a project changes while it serves.

        The series are delivered in the units of the panel
        (`PanelRunner.units`), which the model of the panel resolves: the
        times in the unit the x of a simulation of the same panel is
        delivered in and the values in the unit of the curve they belong
        under, so a reader draws the points on the axes of the curves. A panel
        which declares no study data is answered without its model, every
        other one with the load a run of the panel pays as well.

        Args:
            model: the id of the model.
            panel: the id of the panel.
            variant: the variant whose declaration of the panel the series are
                and whose model resolves their units, as `simulate` does with
                its `variant`; the default variant without.

        Returns:
            The series of the panel, see `sbmlsim.serve.data`; none for a
            panel which declares no study data.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a panel the variant does not declare, a 404.
            UnknownVariant: a 422 for a variant the project does not have.
            HTTPException: a 500 for study data which cannot be read, e.g. a
                dataset which is no file of the project or a column it has
                not, which is a problem of the declaration and not of the
                request; the message is the one of the service and carries
                neither the dataset nor a path; a 503 of `OVERLOADED` for a
                model which has as many requests in the runner as it may,
                which a cold model is loaded by.
        """
        entry, declaration, _ = resolved(model, panel, variant)
        if not declaration.data:
            return PanelDataResponse(series=[])
        key = (model, variant, panel)
        with series_lock:
            kept = series_of.get(key)
        if kept is not None:
            return kept
        try:
            units = runner.units(entry, declaration, variant)
            series = panel_data(entry, declaration, units)
        except ModelBusy:
            raise _overloaded() from None
        except Exception:
            logger.exception(
                "The study data of the panel '%s' of the model '%s' cannot be read.",
                panel,
                model,
            )
            raise HTTPException(status_code=500, detail=FAILED) from None
        response = PanelDataResponse(series=[SeriesPayload.of(one) for one in series])
        with series_lock:
            series_of[key] = response
        return response

    @app.post(
        "/api/models/{model}/panels/{panel}/simulate",
        response_model=SimulateResponse,
    )
    def simulate(model: str, panel: str, request: SimulateRequest) -> Response:
        """Run a panel at the values of its knobs or over a grid of them.

        The route is a sync `def`, which the server runs in its thread pool,
        see the module.

        Args:
            model: the id of the model.
            panel: the id of the panel.
            request: the values of the knobs, the grid and the draws of the
                band, which is read against the limits of `sbmlsim.panel`
                before this runs.

        Returns:
            The curves of the run with their provenance and the hash of the
            resolved request; the stored answer of a request which was
            simulated already, as it is, see `sbmlsim.serve.cache`.

        The declaration which runs is the one of the variant of the request
        (`sbmlsim.project.Project.panels_of`), simulated on the SBML of that
        variant, and the one of the default variant without, simulated on the
        variant it declares.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a panel the variant does not declare, a 404.
            UnknownVariant: a 422 for a variant the project does not have,
                checked before the cache is read.
            HTTPException: a 422 for a knob id the panel does not declare,
                for a value of a knob, or the points of a grid over it,
                which the declaration of the variant does not take
                (`check_values`), and for more draws than the uncertainty of
                the panel holds (`check_draws`), which are the errors of a
                request a run is answered with and which are checked before
                the cache is read,
                a 503 of `OVERLOADED` with a `Retry-After` for a model which
                has as many requests in the runner as it may, see the module,
                and a 500 for every other failure of the run, whose message
                is the one of the service and not of the exception.
        """
        entry, declaration, sha = resolved(model, panel, request.variant)
        return answered(entry, declaration, request, sha)

    def answered(
        entry: ModelEntry, declaration: Panel, request: SimulateRequest, sha: str
    ) -> Response:
        """Run a panel of a request, or read its answer out of the cache.

        The work of `simulate`, which the run of a map panel shares, see
        `simulate_map`.

        Raises:
            HTTPException: see `simulate`.
        """
        # the name of the SBML which runs, so a request which leaves the
        # variant out and one which names the default are one simulation
        variant = (
            request.variant
            or declaration.simulation.variant
            or next(iter(entry.project.variants))
        )
        try:
            check_knobs(declaration, request.values, request.grid)
            check_values(declaration, request.values, request.grid)
            spec_hash = _spec_hash(entry, declaration, request, sha, variant)
            cached = cache.get(spec_hash)
            if cached is not None:
                # the body as it was encoded, so a hit serializes nothing on
                # the event loop of the server (#521)
                return _body(cached)
            # the slot of the runner is held over the run and over the body
            # of its answer, which is the work of the request (#521)
            with runner.admitted(entry.id):
                started = time.perf_counter()
                result = runner.run(
                    entry.id,
                    declaration,
                    request.values,
                    request.grid,
                    variant,
                    draws=request.draws,
                )
                seconds = time.perf_counter() - started
                response = SimulateResponse.of(
                    result,
                    spec_hash=spec_hash,
                    provenance=Provenance(
                        model=entry.id,
                        panel=declaration.id,
                        model_sha256=sha,
                        variant=variant,
                        engine=CORE,
                        sbmlsim=sbmlsim.__version__,
                        seconds=seconds,
                        created=datetime.now(UTC).isoformat(),
                    ),
                )
                body = encode_response(response)
        except (UnknownKnob, DrawsError, SeedError) as error:
            # the ids which are no knobs of the panel, the values which are
            # no values of their knobs (`KnobValueError`), the draws the
            # uncertainty of the panel does not have and the seed a panel of
            # a model with draws does not declare, the messages of a request
            # which carry nothing of the service
            raise HTTPException(status_code=422, detail=str(error)) from None
        except ModelBusy:
            raise _overloaded() from None
        except Exception:
            logger.exception(
                "The panel '%s' of the model '%s' did not run.",
                declaration.id,
                entry.id,
            )
            raise HTTPException(status_code=500, detail=FAILED) from None
        # after the try, so a run which failed stores nothing and the next
        # request of it is run again, as is a run of a point which may have
        # failed by the deadline, a failure of the load of the machine
        # (`sbmlsim.serve.runner.interrupted`)
        if not result.interrupted:
            cache.put(spec_hash, body)
        return _body(body)

    @app.get("/api/models/{model}/maps/{map_id}")
    def map_of(model: str, map_id: str, variant: _Variant = None) -> dict[str, Any]:
        """Get the declaration of a map panel, the payload `mappanel/1`.

        Args:
            model: the id of the model.
            map_id: the id of the map panel.
            variant: the variant whose declaration of the map it is; the
                default variant without.

        Returns:
            The payload, see `sbmlsim.panel.map_payload`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a map panel the variant does not declare, a 404.
            UnknownVariant: a 422 for a variant the project does not have.
        """
        return map_payload(registry.map(model, map_id, variant))

    @app.post(
        "/api/models/{model}/maps/{map_id}/simulate",
        response_model=SimulateResponse,
    )
    def simulate_map(model: str, map_id: str, request: SimulateRequest) -> Response:
        """Run a map panel at the values of its knobs, or over a grid of them.

        A map runs as the panel of every selection it reads
        (`sbmlsim.panel.MapPanel.run_panel`), so its answer is the one of a
        panel: the curve of every target of its readouts and of every curve of
        its zones, which a renderer colours its polygons with at a time. A
        grid is one request of every state of a scan of the page of the map
        (`sbmlsim.panel.PageScan`), a row per point as for a panel, since
        sbmlsim 0.62; a map runs no draws.

        Args:
            model: the id of the model.
            map_id: the id of the map panel.
            request: the values of the knobs and the grid, without draws.

        Returns:
            The curves of the run, see `simulate`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a map panel the variant does not declare, a 404.
            UnknownVariant: a 422 for a variant the project does not have.
            HTTPException: a 422 of `MAP_NO_DRAWS` for a request of draws,
                and the errors of `simulate`.
        """
        if request.draws:
            raise HTTPException(status_code=422, detail=MAP_NO_DRAWS)
        entry = registry.entry(model)
        declared = registry.map(model, map_id, request.variant)
        sha = runner.sha256(
            entry.project.variant_path(
                declared.simulation.variant
                if request.variant is None
                else request.variant
            ).resolve()
        )
        return answered(entry, declared.run_panel(), request, sha)

    def live_of(model: str, figure_id: str, variant: str | None) -> LiveFigure:
        """Get the live figure a request names, derived when the service started.

        A service derives every live figure when it registers its model
        (`sbmlsim.serve.runner.ModelRegistry.of`); a registry built otherwise
        derives it on the first request of it, inside the admission of its
        model.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a live figure the variant does not declare.
            UnknownVariant: for a variant the project does not have.
            HTTPException: a 503 of `OVERLOADED` for a model which has as many
                requests in the runner as it may, and a 500 for a figure which
                cannot be derived, which is a problem of the service and not of
                the request.
        """
        try:
            entry = registry.entry(model)
            # a live figure of a registry which did not derive it at its
            # startup is derived in the admission of its model
            with runner.admitted(entry.id):
                return registry.live(model, figure_id, variant)
        except UnknownModel, UnknownPanel, UnknownVariant:
            raise
        except ModelBusy:
            raise _overloaded() from None
        except Exception:
            logger.exception(
                "The live figure '%s' of the model '%s' cannot be derived.",
                figure_id,
                model,
            )
            raise HTTPException(status_code=500, detail=FAILED) from None

    @app.get("/api/models/{model}/figures/{figure_id}")
    def figure_of_model(
        model: str, figure_id: str, variant: _Variant = None
    ) -> dict[str, Any]:
        """Get a live figure, the payload `livefigure/2`.

        The live figure is derived from a run of its experiment when the
        service registers its model (`sbmlsim.serve.runner.ModelEntry.lives`),
        and a registry built otherwise derives it on the first request of it,
        which is seconds, so the route is a sync `def`.

        Args:
            model: the id of the model.
            figure_id: the id of the live figure.
            variant: the variant whose declaration of the figure it is; the
                default variant without.

        Returns:
            The payload, see `sbmlsim.panel.live_payload`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a live figure the variant does not declare, a
                404.
            UnknownVariant: a 422 for a variant the project does not have.
            HTTPException: a 500 for a figure which cannot be derived.
        """
        return live_payload(live_of(model, figure_id, variant))

    #: the compiled formulas of the bindings of every live figure served, by
    #: the model, the variant of the request and the figure, compiled once
    formulas: dict[tuple[str, str, str], dict[str, dict[str, BindingFormula]]] = {}
    formulas_lock = threading.Lock()

    @app.post(
        "/api/models/{model}/figures/{figure_id}/simulate",
        response_model=LiveSimulateResponse,
    )
    def simulate_figure(
        model: str, figure_id: str, request: SimulateRequest
    ) -> Response:
        """Run the simulations of a live figure at the values of its knobs.

        Every simulation of the figure runs as the panel of the curves bound
        to it (`sbmlsim.panel.LiveFigure.run_panel`) and the curve of every
        bound element is read out of its run, in the units of its axes.

        Args:
            model: the id of the model.
            figure_id: the id of the live figure.
            request: the values of the knobs, without a grid and without draws.

        Returns:
            The curves of the bound elements, see `LiveSimulateResponse`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a live figure the variant does not declare, a
                404.
            UnknownVariant: a 422 for a variant the project does not have.
            HTTPException: a 422 of `ONE_STATE` for a request of a grid or of
                draws, a 422 for a value of a knob the figure does not take,
                a 503 of `OVERLOADED` and a 500 for every other failure.
        """
        if request.grid or request.draws:
            raise HTTPException(status_code=422, detail=ONE_STATE)
        entry = registry.entry(model)
        figure = live_of(model, figure_id, request.variant)
        try:
            shas = {
                name: runner.sha256(entry.project.variant_path(name).resolve())
                for name in sorted(
                    {
                        simulation.variant or next(iter(entry.project.variants))
                        for simulation in figure.simulations.values()
                    }
                )
            }
            panels = {key: figure.run_panel(key) for key in figure.simulations}
            for one in panels.values():
                check_knobs(one, request.values, {})
                check_values(one, request.values, {})
            spec_hash = _live_hash(entry, figure, request, shas)
            cached = cache.get(spec_hash)
            if cached is not None:
                return _body(cached)
            with runner.admitted(entry.id):
                started = time.perf_counter()
                results = {
                    key: runner.run(entry.id, one, request.values, {})
                    for key, one in panels.items()
                }
                seconds = time.perf_counter() - started
                key = (entry.id, request.variant or "", figure.id)
                with formulas_lock:
                    compiled = formulas.get(key)
                if compiled is None:
                    compiled = binding_formulas(entry, figure, runner)
                    with formulas_lock:
                        formulas[key] = compiled
                elements = _live_elements(figure, results, compiled)
                failed = [key for key, result in results.items() if result.failed]
                response = LiveSimulateResponse(
                    spec_hash=spec_hash,
                    elements=elements,
                    provenance=Provenance(
                        model=entry.id,
                        panel=figure.id,
                        model_sha256=next(iter(shas.values()), ""),
                        variant=next(iter(shas), ""),
                        engine=CORE,
                        sbmlsim=sbmlsim.__version__,
                        seconds=seconds,
                        created=datetime.now(UTC).isoformat(),
                    ),
                    status=LiveStatus(
                        ok=not failed, simulations=len(results), failed=failed
                    ),
                )
                body = encode_response(response)
        except (UnknownKnob, SeedError) as error:
            raise HTTPException(status_code=422, detail=str(error)) from None
        except ModelBusy:
            raise _overloaded() from None
        except Exception:
            logger.exception(
                "The live figure '%s' of the model '%s' did not run.", figure_id, model
            )
            raise HTTPException(status_code=500, detail=FAILED) from None
        if not any(result.interrupted for result in results.values()):
            cache.put(spec_hash, body)
        return _body(body)

    @app.get("/api/models/{model}/populations/{population}")
    def population_of(
        model: str, population: str, variant: _Variant = None
    ) -> dict[str, Any]:
        """Get the declaration of a population panel, the payload `populationpanel/1`.

        Args:
            model: the id of the model.
            population: the id of the population panel.
            variant: the variant whose declaration of the population panel it
                is; the default variant without.

        Returns:
            The payload, see `sbmlsim.panel.population_payload`.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a population panel the variant does not declare,
                a 404.
            UnknownVariant: a 422 for a variant the project does not have.
        """
        return population_payload(registry.population(model, population, variant))

    @app.post(
        "/api/models/{model}/populations/{population}/simulate",
        response_model=PopulationResponse,
    )
    def simulate_population(
        model: str, population: str, request: PopulationRequest
    ) -> Response:
        """Run the patients of a population panel at one value of its scan.

        A request is one value of the scan, so a page of a population sends
        one request per value and the runner admits each as the run of a
        panel (`sbmlsim.serve.runner.PanelRunner.population`). The state of the
        knobs is checked before anything is loaded or read from the cache
        (`sbmlsim.serve.population.population_state`), and the answer is kept
        in the cache of the application under its `spec_hash`
        (`_population_hash`) and served again by `GET /api/sim/{spec_hash}`,
        as the answer of a panel is.

        Args:
            model: the id of the model.
            population: the id of the population panel.
            request: the values of the knobs, the value of the scan and the
                variant.

        Returns:
            The scalars and the draws of every patient with their provenance
            and the hash of the resolved request, see `PopulationResponse`;
            the stored answer of a request which ran already, as it is.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            UnknownPanel: for a population panel the variant does not declare,
                a 404.
            UnknownVariant: a 422 for a variant the project does not have.
            HTTPException: a 422 for a knob id the panel does not declare, a
                value its knob does not take, `null` of a knob which is not
                optional, a value of the knob of the scan and a value of the
                scan which is none of its values, checked before the cache is
                read; a 503 of `OVERLOADED` with a `Retry-After` for a model
                which has as many requests in the runner as it may, and a 500
                for every other failure of the run.
        """
        entry = registry.entry(model)
        declaration = registry.population(model, population, request.variant)
        try:
            population_state(declaration, request.values, request.scan)
            # the name of the SBML which runs, resolved once, so a request
            # which leaves the variant out and one which names the default
            # are one run, and the hash names the variant which runs
            variant = runner.population_variant(entry, declaration, request.variant)
            sha = runner.population_sha256(entry, declaration, variant)
            spec_hash = _population_hash(entry, declaration, request, sha, variant)
            cached = cache.get(spec_hash)
            if cached is not None:
                return _body(cached)
            # the slot of the runner is held over the run and over the body
            # of its answer, as for a panel (#521)
            with runner.admitted(entry.id):
                result = runner.population(
                    entry, declaration, request.values, request.scan, variant
                )
                response = PopulationResponse.of(
                    result,
                    spec_hash=spec_hash,
                    provenance=Provenance(
                        model=entry.id,
                        panel=declaration.id,
                        model_sha256=result.model_sha256,
                        variant=result.variant,
                        engine=CORE,
                        sbmlsim=sbmlsim.__version__,
                        seconds=result.seconds,
                        created=datetime.now(UTC).isoformat(),
                    ),
                )
                body = encode_response(response)
        except (UnknownKnob, SeedError) as error:
            # the ids which are no knobs, the values which are no values of
            # their knobs and the values of the scan which are none of it
            # (`KnobValueError`), and the seed a population of a model with
            # draws does not declare, the messages of a request
            raise HTTPException(status_code=422, detail=str(error)) from None
        except ModelBusy:
            raise _overloaded() from None
        except Exception:
            logger.exception(
                "The population panel '%s' of the model '%s' did not run.",
                declaration.id,
                entry.id,
            )
            raise HTTPException(status_code=500, detail=FAILED) from None
        # a run whose patients may have failed by the deadline is run again
        if not result.interrupted:
            cache.put(spec_hash, body)
        return _body(body)

    @app.get("/api/sim/{spec_hash}", response_model=SimulateResponse)
    def stored(spec_hash: str) -> Response:
        """Get the answer of a simulation by the hash of its request.

        The body of a hash is the one answer of that request, see
        `_spec_hash`, so it is served as immutable and a reader who follows a
        link of a hash fetches it once.

        The shape of the hash is checked before anything is looked up, and a
        hash the service does not hold is answered with the same fixed message
        whatever its shape, so the route carries nothing of the service and is
        no surface to probe it with.

        Args:
            spec_hash: the `spec_hash` of a response, 64 lower case
                hexadecimal digits.

        Returns:
            The response as it was stored, its provenance included: the
            seconds and the time of the run which computed it.

        Raises:
            HTTPException: a 404 for a hash which is not stored.
        """
        if HASH.fullmatch(spec_hash) is None:
            raise HTTPException(status_code=404, detail=NOT_STORED)
        body = cache.get(spec_hash)
        if body is None:
            raise HTTPException(status_code=404, detail=NOT_STORED)
        return _body(body, headers={"cache-control": CACHE_CONTROL})

    if store is not None:
        _add_job_routes(app, registry, store)

    async def unprocessable(request: Request, exc: Exception) -> JSONResponse:
        """Answer a variant which the model does not have with a 422.

        Args:
            request: the request which named it.
            exc: the `UnknownVariant` of the registry.

        Returns:
            The body `{"detail": ...}` of the message of the exception, which
            names the model and its variants and nothing of the service.
        """
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    async def not_found(request: Request, exc: Exception) -> JSONResponse:
        """Answer a model or a panel which is not served with a 404.

        Args:
            request: the request which named it.
            exc: the `UnknownModel` or `UnknownPanel` of the registry.

        Returns:
            The body `{"detail": ...}` of the message of the exception, which
            names the id the request gave and nothing of the service.
        """
        return JSONResponse(status_code=404, content={"detail": str(exc)})

    async def invalid(request: Request, exc: Exception) -> JSONResponse:
        """Answer a body which is not a `SimulateRequest` with a 422.

        The body of the answer is what is wrong and not what was sent: the
        `type`, the `loc` and the `msg` of at most `MAX_ERRORS` errors of
        pydantic, never its `input` and never its `ctx`, which FastAPI's own
        handler repeats, and every part of a `loc` at most `MAX_ID`
        characters, since the key of a mapping is a part of it, so the answer
        of a large body is small and carries nothing back.

        Args:
            request: the request which was read.
            exc: the `RequestValidationError` of the body.

        Returns:
            The body `{"detail": [...]}` of the errors.
        """
        errors = exc.errors() if isinstance(exc, RequestValidationError) else []
        return JSONResponse(
            status_code=422,
            content={
                "detail": [
                    {
                        "type": str(error.get("type", "")),
                        "loc": [str(part)[:MAX_ID] for part in error.get("loc", ())],
                        "msg": str(error.get("msg", "")),
                    }
                    for error in errors[:MAX_ERRORS]
                ]
            },
        )

    app.add_exception_handler(UnknownModel, not_found)
    app.add_exception_handler(UnknownPanel, not_found)
    app.add_exception_handler(UnknownVariant, unprocessable)
    app.add_exception_handler(RequestValidationError, invalid)
    if allow_origins:
        # `allow_headers` is open because the service takes no credential:
        # `allow_credentials` stays `False`, so a browser sends no cookie and
        # no authorization header of another origin
        app.add_middleware(
            CORSMiddleware,
            allow_origins=list(allow_origins),
            allow_methods=["GET", "POST"],
            allow_headers=["*"],
        )
    if static is not None:
        # after the routes of the API, which a mount at the root would shadow
        app.mount("/", StaticFiles(directory=static, html=True), name="static")
    logger.info("The service serves the models %s.", list(registry.ids()))
    return app


def _add_job_routes(app: FastAPI, registry: ModelRegistry, store: JobStore) -> None:
    """Add the routes of the jobs of the simulation experiments to an application.

    They are the routes of an application created with `experiments`, see
    `create_app` and the module.

    Args:
        app: the application.
        registry: the models a submission may name.
        store: the store of the jobs, which the routes submit to and read.
    """

    @app.post("/api/models/{model}/experiments", status_code=202)
    def submit_experiments(model: str, request: ExperimentsRequest) -> JobResponse:
        """Submit the simulation experiments of a model as a job.

        The experiments of a model are minutes and not seconds, so the route
        answers the job which was created and not its result: a caller follows
        it with `GET /api/jobs/{job_id}` and fetches its figures once it is
        `done`.

        The route is a sync `def`, which the server runs in its thread pool:
        the names of the experiments are checked against the ones of the model
        before the job is created, which imports them.

        Args:
            model: the id of the model.
            request: the names of the groups and experiment classes which run.

        Returns:
            The job as it was created, `queued`, with a 202.

        Raises:
            UnknownModel: for a model which is not served, a 404.
            HTTPException: a 422 for a name the model does not have, which
                submits nothing, a 429 for a service which runs as many
                experiments as it keeps in flight, and a 500 for every other
                failure of the submission, e.g. a model without simulation
                experiments, whose message is the one of the service.
        """
        entry = registry.entry(model)
        try:
            job = store.submit(entry, request.experiments)
        except UnknownExperiment as error:
            # the names which are no experiments of the model, the one message
            # of a submission which carries nothing of the service
            raise HTTPException(status_code=422, detail=str(error)) from None
        except TooManyJobs:
            raise HTTPException(status_code=429, detail=BUSY) from None
        except Exception:
            logger.exception(
                "The experiments %s of the model '%s' were not submitted.",
                request.experiments,
                model,
            )
            raise HTTPException(status_code=500, detail=FAILED) from None
        return JobResponse.of(job)

    @app.get("/api/jobs/{job_id}")
    def job_of(job_id: str) -> JobResponse:
        """Get a job of the service as it is now, with its figures.

        The figures are the ones which are in the directory of the job when it
        is asked for, read from that directory, so the route is a sync `def`
        and reads it in the thread pool of the server. A run collects them at
        its end, so a job which is not finished usually has none, and a poll
        which lands in that window sees some of them on a `running` job.

        Args:
            job_id: the id of the job, the one its submission answered.

        Returns:
            The job with the figures its directory holds.

        Raises:
            HTTPException: a 404 of `NO_JOB` for an id the service does not
                hold, which is every id of another application as well, since
                the jobs belong to the one which ran them.
        """
        job = store.job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=NO_JOB)
        return JobResponse.of(job, store.figures(job_id))

    @app.get("/api/jobs/{job_id}/figures/{path:path}")
    def figure_of(job_id: str, path: str) -> FileResponse:
        """Get one figure of a job, by a path of the job itself.

        The path is the one the job lists (`JobResponse.figures`) and is
        resolved against the directory of that job: a path which leaves it,
        over `..`, as an absolute path or through a symbolic link, is a 404 of
        the same message as a figure which does not exist, so no path of the
        host is reachable and the route tells a caller nothing about one.

        Args:
            job_id: the id of the job.
            path: the path of the figure relative to the directory of the job,
                e.g. `_figures/Study_Fig1.svg`.

        Returns:
            The file, whose media type is the one of its name.

        Raises:
            HTTPException: a 404 of `NO_FIGURE` for an id the service does not
                hold and for a path which is no file of its job.
        """
        file = store.figure(job_id, path)
        if file is None:
            raise HTTPException(status_code=404, detail=NO_FIGURE)
        return FileResponse(file)


def _overloaded() -> HTTPException:
    """Get the 503 of a request of a model which is saturated, see the module.

    Returns:
        The exception of the status 503, the body `OVERLOADED` and the header
        `Retry-After` of `RETRY_AFTER` seconds.
    """
    return HTTPException(
        status_code=503,
        detail=OVERLOADED,
        headers={"Retry-After": str(RETRY_AFTER)},
    )


def _temporary_root() -> Path:
    """Get the directory of the jobs of an application which was given no store.

    The directory is a name of its own under the temporary directory of the
    system and is not created here: the store creates its root with the first
    job it takes (and reads it by its owner alone), so an application which
    never runs one leaves nothing behind, which `tempfile.mkdtemp` would not.
    The name carries a `uuid4`, so two applications of one process never share
    their jobs and no other process guesses the name.

    Returns:
        The directory, which does not exist.
    """
    return Path(tempfile.gettempdir()) / f"{JOBS_PREFIX}{uuid.uuid4().hex}"


def _remove_jobs(root: Path) -> None:
    """Remove the directory of the jobs of an application which created it.

    It is the finalizer of such a store as well as the last step of the
    lifespan, so it tolerates a root which was never created, which is every
    application whose jobs nobody ran. It logs nothing: a finalizer which runs
    while the interpreter shuts down may run after the handlers of logging
    were closed.

    Args:
        root: the directory of the jobs, which may not exist.
    """
    shutil.rmtree(root, ignore_errors=True)


def _body(body: bytes, headers: dict[str, str] | None = None) -> Response:
    """Get the answer of a route as the JSON body which was encoded already.

    A route answers with the bytes and not with the model, so the body of an
    answer is serialized once, in the thread of the request which computed it,
    and never on the event loop of the server, see `sbmlsim.serve.cache`
    (#521).

    Args:
        body: the body, see `sbmlsim.serve.cache.encode_response`.
        headers: the headers of the answer next to its type.

    Returns:
        The response of the body as JSON.
    """
    return Response(content=body, media_type="application/json", headers=headers)


def binding_formulas(
    entry: ModelEntry, figure: LiveFigure, runner: PanelRunner
) -> dict[str, dict[str, BindingFormula]]:
    """Compile the formulas of the bindings of a live figure, once per figure.

    Every formula of a binding is compiled against the warm model of the
    variant of its simulations, which is one (`sbmlsim.panel.LiveFigure`), with
    `sbmlsim.live.binding_formula`, its factor and its unit with it; a binding
    reads selections and no knob.

    Args:
        entry: the model.
        figure: the live figure.
        runner: the runner, whose warm models resolve the units.

    Returns:
        By the id of every bound element the compiled `x` (none for the time),
        `y` and `yerr` (none without).
    """
    from sbmlsim.live import binding_formula

    compiled: dict[str, dict[str, BindingFormula]] = {}
    for binding in figure.bindings:
        model = runner.model(entry, figure.simulations[binding.simulations[0]].variant)
        compiled[binding.element] = {
            name: binding_formula(model, formula, (), unit)
            for name, formula, unit in (
                ("x", binding.x, binding.x_unit),
                ("y", binding.y, binding.unit),
                ("yerr", binding.yerr, binding.unit),
            )
            if formula is not None and formula != "time"
        }
    return compiled


def _live_elements(
    figure: LiveFigure,
    results: Mapping[str, PanelResult],
    compiled: Mapping[str, Mapping[str, BindingFormula]],
) -> dict[str, LiveElementPayload]:
    """Evaluate the formulas of the bindings of a live figure on its runs.

    The curves of a run are the selections the bindings read, in the units of
    the model (`sbmlsim.panel.LiveFigure.run_panel`), and the x, the y and the
    error of a binding are its formulas evaluated on them time by time, times
    the factor into the unit of their axes (`sbmlsim.live.evaluate_binding`);
    the x of the time is the output of the run in the `x_unit` of its
    simulation. A binding of points is its formulas evaluated on one row of
    the run of every point, see `_point_values`.

    Args:
        figure: the live figure.
        results: the result of every simulation by its key.
        compiled: the compiled formulas of the bindings, see `binding_formulas`.

    Returns:
        The curve of every bound element.
    """
    from sbmlsim.live import evaluate_binding

    elements: dict[str, LiveElementPayload] = {}
    for binding in figure.bindings:
        evaluated = compiled[binding.element]
        if binding.simulation is None:
            x_points, y_points = _point_values(binding, results, evaluated)
            elements[binding.element] = LiveElementPayload(
                simulation=None,
                points=list(binding.points),
                x=x_points,
                y=y_points,
                x_unit=evaluated["x"].unit,
                unit=evaluated["y"].unit,
                yerr=None,
            )
            continue
        result = results[binding.simulation]
        columns = {
            selection: np.asarray(result.curves[selection][0], dtype=float)
            for selection in binding.selections
        }
        rows = len(result.x)
        curves = {
            name: evaluate_binding(one, columns, {}, rows)
            for name, one in evaluated.items()
        }
        if binding.x == "time":
            x, x_unit = list(result.x), result.units[X]
        else:
            x, x_unit = [float(value) for value in curves["x"]], evaluated["x"].unit
        yerr = curves.get("yerr")
        elements[binding.element] = LiveElementPayload(
            simulation=binding.simulation,
            points=None,
            x=x,
            y=_finite_or_none(curves["y"]),
            x_unit=x_unit,
            unit=evaluated["y"].unit,
            yerr=None if yerr is None else _finite_or_none(yerr),
        )
    return elements


def _point_values(
    binding: LiveBinding,
    results: Mapping[str, PanelResult],
    evaluated: Mapping[str, BindingFormula],
) -> tuple[list[float | None], list[float | None]]:
    """Evaluate a binding of points on the row of its time of the run of every point.

    The row of a point is the last row of its run whose time is the `at` of
    the binding (`sbmlsim.panel.LiveBinding`): a simulation of a point
    delivers its time in the time unit of the model, with its shift, so the
    row is found by the equality of the doubles, and of the two rows of a
    change it is the state after it, as the reduction `at(x, t)` of an
    observable reads it. The x and the y of the point are the formulas of the
    binding evaluated on that row alone.

    Args:
        binding: the binding of points.
        results: the result of every simulation by its key.
        evaluated: the compiled `x` and `y` of the binding, see
            `binding_formulas`.

    Returns:
        The x and the y of every point, in the order of the points; `None` for
        a point whose run failed or has no row of the time, and for a value
        which is not finite.
    """
    from sbmlsim.live import evaluate_binding

    xs: list[float | None] = []
    ys: list[float | None] = []
    for key in binding.points:
        result = results[key]
        rows = [k for k, time in enumerate(result.x) if time == binding.at]
        if result.failed or not rows:
            xs.append(None)
            ys.append(None)
            continue
        row = rows[-1]
        columns = {
            selection: np.asarray([result.curves[selection][0][row]], dtype=float)
            for selection in binding.selections
        }
        for values, name in ((xs, "x"), (ys, "y")):
            values.extend(
                _finite_or_none(evaluate_binding(evaluated[name], columns, {}, 1))
            )
    return xs, ys


def _finite_or_none(values: np.ndarray) -> list[float | None]:
    """Get the values of a curve, a value which is not finite `None`."""
    return [float(value) if math.isfinite(value) else None for value in values]


def _live_hash(
    entry: ModelEntry,
    figure: LiveFigure,
    request: SimulateRequest,
    model_sha256: Mapping[str, str],
) -> str:
    """Get the hash which identifies what a request of a live figure simulated.

    It is the hash of the resolved request as `_spec_hash` is: the bindings,
    the simulations and the knobs of the figure, the value of every knob, the
    sha256 of the SBML of every variant its simulations run on and the
    settings of the simulator; the spec of the figure draws nothing of a run
    and is no part of it.

    Args:
        entry: the model of the request.
        figure: the live figure.
        request: the values of the knobs.
        model_sha256: the sha256 of the SBML of every variant which runs, by
            its name.

    Returns:
        The sha256 of the canonical JSON.
    """
    payload = live_payload(figure)
    return canonical_json_sha256(
        {
            "contract": LIVE_CONTRACT,
            "model": entry.id,
            "figure": figure.id,
            "declaration": {
                name: payload[name] for name in ("bindings", "simulations", "axes")
            },
            "model_sha256": dict(model_sha256),
            "values": {
                knob.id: float(request.values.get(knob.id, knob.default))
                for knob in figure.knobs
            },
            "simulator": entry.project.simulator.model_dump(mode="json"),
            "versions": VERSIONS,
        }
    )


def _population_hash(
    entry: ModelEntry,
    panel: PopulationPanel,
    request: PopulationRequest,
    model_sha256: str,
    variant: str,
) -> str:
    """Get the hash which identifies what a request of a population ran.

    It is the hash of the resolved request as `_spec_hash` is: the declaration
    of the population panel whole (`population_payload`) and its compiled
    population (`sbmlsim.panel.PopulationPanel.compiled`), the sha256 of the
    population SBML which runs, the value of every knob but the knob of the
    scan, the value of the scan, the settings of the simulator and the
    versions (`VERSIONS`).

    The value of a knob is the resolved one, so two requests of one run have
    one hash: a knob the request gives is its value, `null` for an optional
    knob which is unknown; an optional knob which the request leaves out is
    unknown and `null` as well, and any other knob left out its `default`.

    Args:
        entry: the model of the request.
        panel: the population panel.
        request: the values of the knobs and the value of the scan.
        model_sha256: the sha256 of the population SBML which runs
            (`sbmlsim.serve.runner.PanelRunner.population_sha256`).
        variant: the name of the variant which runs, the one the request
            names, else the one the panel declares, else the default variant
            of the project.

    Returns:
        The sha256 of the canonical JSON, see
        `sbmlsim.hashing.canonical_json_sha256`.
    """
    values: dict[str, float | None] = {}
    for knob in panel.knobs:
        if knob.id == panel.scan.knob:
            continue
        if knob.id in request.values:
            given = request.values[knob.id]
            values[knob.id] = None if given is None else float(given)
        else:
            values[knob.id] = None if knob.optional else float(knob.default)
    return canonical_json_sha256(
        {
            "contract": POPULATION_RESULT_CONTRACT,
            "model": entry.id,
            "population": panel.id,
            "declaration": population_payload(panel),
            "compiled": panel.compiled().payload(),
            "variant": variant,
            "model_sha256": model_sha256,
            "values": values,
            "scan": float(request.scan),
            "simulator": entry.project.simulator.model_dump(mode="json"),
            "versions": VERSIONS,
        }
    )


def _noise_of(entry: ModelEntry, panel: Panel, draws: int | None) -> dict[str, Any]:
    """Get the fitted noise of the curves of a request of draws to hash.

    The noise of the observables of the curves of the panel, with the unit of
    its additive SD; none without draws or without such noise, which keeps
    the hash a request had before.
    """
    noise = entry.noise() if draws else None
    if not noise:
        return {}
    curves = {curve.id for curve in panel.curves}
    found = [
        [experiment, yid, {**one.to_dict(), "unit": one.unit}]
        for experiment, yid, one in noise.entries
        if yid in curves
    ]
    return {"noise": found} if found else {}


def _spec_hash(
    entry: ModelEntry,
    panel: Panel,
    request: SimulateRequest,
    model_sha256: str,
    variant: str,
) -> str:
    """Get the hash which identifies what a request simulated.

    The hash is the one of the resolved request: a knob which the request
    leaves out is its `default`, so two requests which run the same simulation
    have one hash, and the model is its sha256 and not its path, so the hash
    does not depend on where the service keeps its models.

    The settings of the simulator of the project are hashed whole: the
    tolerances and the settings of the integrator are the numbers of the
    curves.

    The versions of sbmlsim and sbmlsim-core are part of it (`VERSIONS`): an
    answer is served by its hash as immutable, so the answer of another
    version of the engine has another hash.

    The declaration of the panel is hashed whole (`panel_payload`) and not by
    its id: a panel which a project declares or overrides
    (`sbmlsim.project.Project.panels`) changes no SBML and so no
    `model_sha256`, and a changed declaration must not answer under the hash
    of the one before it, which a cache of the responses reads.

    The draws of the uncertainty are the resolved ones (`check_draws`), so a
    request which asks a panel of the curves alone for draws has the hash of
    the request without them, which is the answer it gets.

    A request of draws hashes the fitted noise of the adopted fits as well,
    whose prediction bands its answer carries: the records give it, not the
    SBML of `model_sha256`.

    Args:
        entry: the model of the request.
        panel: the panel of the request.
        request: the values of the knobs and the grid.
        model_sha256: the sha256 of the SBML file which is simulated.
        variant: the name of the variant which is simulated, the one the
            request names, else the one the panel declares, else the default
            variant of the project.

    Returns:
        The sha256 of the canonical JSON, see
        `sbmlsim.hashing.canonical_json_sha256`.
    """
    return canonical_json_sha256(
        {
            "contract": CONTRACT,
            "model": entry.id,
            "panel": panel.id,
            "declaration": panel_payload(panel),
            "variant": variant,
            "model_sha256": model_sha256,
            "values": {
                knob.id: float(request.values.get(knob.id, knob.default))
                for knob in panel.knobs
                if knob.id not in request.grid
            },
            # a count as the number it was, so the hash of a request of a
            # count is the one it had before a grid could be of values
            "grid": {
                knob.id: (
                    points
                    if isinstance(points := request.grid[knob.id], int)
                    else [float(value) for value in points]
                )
                for knob in panel.knobs
                if knob.id in request.grid
            },
            "draws": (draws := check_draws(panel, request.draws)),
            "simulator": entry.project.simulator.model_dump(mode="json"),
            "versions": VERSIONS,
            # the fitted noise of the prediction bands of the draws, which
            # the records of the adopted fits give and no SBML; a request
            # without it keeps the hash it had
            **_noise_of(entry, panel, draws),
        }
    )
