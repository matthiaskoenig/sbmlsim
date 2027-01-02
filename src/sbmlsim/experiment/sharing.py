"""Schedule a study and the figures which include it on the same worker.

Only an explicit reference to another experiment is considered. The reference
controls scheduling, never correctness: each worker checks the actual native
requests of its two tasks, including every value and the order of the draws.
The handoffs stay in the worker and are released when the batch ends.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING

from sbmlsim.result import ScanResult
from sbmlsim.result.scan import STATUS, TIME
from sbmlsim.simulation import Scan
from sbmlsim.simulator import ScanError, UnsupportedModelError

if TYPE_CHECKING:
    from collections.abc import Mapping

    from sbmlsim.experiment.experiment import SimulationExperiment
    from sbmlsim.model import SBMLModel
    from sbmlsim.simulation import Simulation
    from sbmlsim.simulator import OnError, Simulator

TaskId = tuple[str, str]


@dataclass(frozen=True)
class Link:
    """The columns of one task which another task also reads."""

    source: TaskId
    target: TaskId
    selections: frozenset[str]


@dataclass(frozen=True)
class Batch:
    """Studies followed by the figures consuming them, in one process."""

    names: tuple[str, ...]
    links: tuple[Link, ...] = ()


def batches(
    experiments: Mapping[str, SimulationExperiment], enabled: bool
) -> list[Batch]:
    """Group explicitly related tasks, keeping unrelated experiments independent."""
    references = {
        sid: sources
        for sid, experiment in experiments.items()
        if enabled and (sources := experiment.simulation_sources())
    }
    if not references:
        return [Batch((sid,)) for sid in experiments]

    # A model may have multiple tasks of the same simulation. Resolve the
    # actual model of each task, including the sex-specific builds of a study.
    tasks: dict[tuple[str, str], list[str]] = defaultdict(list)
    participants = set(references)
    for aliases in references.values():
        participants.update(source[0] for source in aliases.values())
    outputs = {}
    for sid, experiment in experiments.items():
        if sid not in participants:
            continue
        outputs[sid] = experiment._task_outputs()
        for key, task in experiment._tasks.items():
            tasks[sid, task.simulation_id].append(key)

    links: dict[str, list[Link]] = defaultdict(list)
    groups = {sid: {sid} for sid in experiments}
    for sid, aliases in references.items():
        figure = experiments[sid]
        for key, task in figure._tasks.items():
            source = aliases.get(task.simulation_id)
            if source is None or source[0] in references:
                continue
            observed, columns = outputs[sid][key]
            if observed:
                continue
            study = source[0]
            for other in tasks.get(source, ()):
                producer = experiments[study]
                parent = producer._tasks[other]
                if (
                    producer._models[parent.model_id]
                    is not figure._models[task.model_id]
                ):
                    continue
                observables, _ = outputs[study][other]
                if observables:
                    continue
                links[study].append(
                    Link((study, other), (sid, key), frozenset(columns))
                )
                if groups[sid] is not groups[study]:
                    merged = groups[sid] | groups[study]
                    for name in merged:
                        groups[name] = merged
                break

    result = []
    order = {sid: i for i, sid in enumerate(experiments)}
    for sid in experiments:
        if sid not in groups:
            continue
        members = sorted(groups[sid], key=lambda s: (s in references, order[s]))
        for name in members:
            del groups[name]
        result.append(
            Batch(tuple(members), tuple(link for s in members for link in links[s]))
        )
    return result


def _project(result: ScanResult, columns: frozenset[str], *, copy: bool) -> ScanResult:
    """Keep coordinates, ragged times, status flags and errors with the requested columns."""
    drop = [s for s in result.variables if s not in columns]
    ds = result.ds.drop_vars(drop).copy(deep=copy)
    ds.attrs["units"] = {k: v for k, v in result.units.items() if k not in drop}
    return ScanResult(ds)


@dataclass
class _Projection:
    """One pending block for all figures which read the same columns."""

    model: SBMLModel
    signature: str
    retain_from: tuple[float, str] | None
    result: ScanResult
    remaining: int = 0


class Transfers:
    """Single-use task outputs for one batch, projected before a study plots."""

    def __init__(self, batch: Batch):
        """Connect the producers of the batch to just their consumers."""
        self.targets: dict[TaskId, list[Link]] = defaultdict(list)
        self.pending: dict[TaskId, _Projection] = {}
        for link in batch.links:
            self.targets[link.source].append(link)

    def run(
        self,
        task: TaskId,
        simulator: Simulator,
        model: SBMLModel,
        scan: Scan | Simulation,
        *,
        on_error: OnError,
        retain_from: tuple[float, str] | None,
        progress: bool | None,
    ) -> ScanResult:
        """Transfer exactly equivalent solves, else run the task normally."""

        def solve() -> ScanResult:
            return simulator.run(
                model,
                scan,
                on_error=on_error,
                retain_from=retain_from,
                progress=progress,
            )

        received = self.pending.pop(task, None)
        targets = self.targets.pop(task, [])
        if received is None and not targets:
            return solve()
        from sbmlsim.simulator.scan_core import request_text, scan_request

        # Apply the simulator's tolerances just as Simulator.run does.
        loaded = simulator.load(model)
        request = scan_request(loaded, scan, on_error=on_error)
        columns = set(request.pop("selections")) - {TIME}
        signature = request_text(request)
        if received is not None:
            received.remaining -= 1
            if (
                received.model is loaded
                and received.signature == signature
                and received.retain_from == retain_from
                and columns == set(received.result.variables)
            ):
                if received.remaining:
                    # Each consumer owns its data, but all the figures still
                    # waiting for this task need just one copy.
                    return ScanResult(received.result.ds.copy(deep=True))
                return received.result
        if not targets:
            return solve()
        # A scanned parameter is a coordinate when it is not also a
        # timecourse. Dropping such a curve would lose that coordinate.
        coordinates = {s for dim in Scan.of(scan).dimensions for s in dim.values}
        targets = [
            link
            for link in targets
            if coordinates.isdisjoint(link.selections ^ columns)
            and all(loaded.has_selection(s) for s in link.selections - columns)
        ]
        if not targets:
            return solve()

        extra = set().union(*(link.selections for link in targets)) - columns
        if extra:
            # One solve of the union. An additional output must never cause a
            # study to fail, even for one flagged point of a scan.
            original_selections = list(loaded.selections or ())
            try:
                loaded.set_selections(sorted({*original_selections, *extra}))
                result = solve()
            except ScanError, ValueError, UnsupportedModelError:
                result = None
            finally:
                loaded.set_selections(original_selections)
            if result is None or (STATUS in result and result.array(STATUS).any()):
                return solve()
        else:
            result = solve()
        projections: dict[frozenset[str], _Projection] = {}
        for link in targets:
            if not link.selections.issubset(result.variables):
                continue
            if link.selections not in projections:
                projections[link.selections] = _Projection(
                    loaded,
                    signature,
                    retain_from,
                    _project(result, link.selections, copy=True),
                )
            block = projections[link.selections]
            block.remaining += 1
            self.pending[link.target] = block
        return _project(result, frozenset(columns), copy=False) if extra else result
