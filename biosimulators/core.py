"""Run SBML time courses for the BioSimulators SED-ML executor."""

import math
import warnings
from functools import partial
from pathlib import Path

import numpy as np
from biosimulators_utils.combine.exec import exec_sedml_docs_in_archive
from biosimulators_utils.config import get_config
from biosimulators_utils.log.data_model import StandardOutputErrorCapturerLevel
from biosimulators_utils.report.data_model import VariableResults
from biosimulators_utils.sedml.data_model import Symbol, UniformTimeCourseSimulation
from biosimulators_utils.sedml.exec import exec_sed_doc
from kisao import AlgorithmSubstitutionPolicy
from kisao.utils import get_preferred_substitute_algorithm_by_ids
from lxml import etree

from sbmlsim.simulation import Simulation
from sbmlsim.simulator import Simulator

CVODE = "KISAO_0000019"
TOLERANCES = {
    "KISAO_0000209": "relative_tolerance",
    "KISAO_0000211": "absolute_tolerance",
}


def integrator_settings(algorithm, policy):
    """Apply only parameters of the selected algorithm."""
    settings = {"relative_tolerance": 1e-8, "absolute_tolerance": 1e-12}
    if algorithm.kisao_id != CVODE:
        get_preferred_substitute_algorithm_by_ids(algorithm.kisao_id, [CVODE], policy)
        return settings
    for change in algorithm.changes:
        name = TOLERANCES.get(change.kisao_id)
        if name is None:
            message = f"Unsupported CVODE parameter {change.kisao_id}"
            if policy == AlgorithmSubstitutionPolicy.NONE:
                raise ValueError(message)
            warnings.warn(message, stacklevel=2)
            continue
        value = float(change.new_value)
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
        settings[name] = value
    return settings


def selection(variable, tree):
    """Map one XPath to the SBML symbol's value, respecting species units."""
    if variable.symbol == Symbol.time.value:
        return "time"
    if variable.symbol or not variable.target:
        raise ValueError(f"Unsupported SED-ML symbol {variable.symbol}")
    matches = tree.xpath(
        variable.target,
        namespaces={k: v for k, v in variable.target_namespaces.items() if k},
    )
    if (
        not isinstance(matches, list)
        or len(matches) != 1
        or not isinstance(matches[0], etree._Element)
    ):
        raise ValueError(f"Expected one SBML element for {variable.target}")
    element = matches[0]
    kind = etree.QName(element).localname
    sid = element.get("id")
    if not sid or kind not in {"compartment", "parameter", "species", "reaction"}:
        raise ValueError(f"Unsupported SBML target {variable.target}")
    if kind == "species" and element.get("hasOnlySubstanceUnits") not in {"true", "1"}:
        return f"[{sid}]"
    return sid


def exec_task(task, variables, preprocessed_task=None, log=None, config=None):
    """Return one vector per SED-ML variable, including both output endpoints."""
    sim = task.simulation
    if not isinstance(sim, UniformTimeCourseSimulation):
        raise ValueError("Only uniformTimeCourse simulations are supported")
    if not task.model.language.startswith("urn:sedml:language:sbml"):
        raise ValueError("Expected an SBML model")
    settings = integrator_settings(
        sim.algorithm, (config or get_config()).ALGORITHM_SUBSTITUTION_POLICY
    )
    if log is not None:
        log.algorithm = CVODE
        log.simulator_details = settings
    path = Path(task.model.source)
    tree = etree.parse(str(path), etree.XMLParser(resolve_entities=False))
    targets = {v.id: selection(v, tree) for v in variables}
    times = np.linspace(
        sim.output_start_time, sim.output_end_time, sim.number_of_steps + 1
    )
    simulator = Simulator(**settings)
    model = simulator.load(path)
    model.set_selections(list(dict.fromkeys(["time", *targets.values()])))
    result = simulator.run(
        model,
        Simulation(
            start=sim.initial_time, end=sim.output_end_time, times=times.tolist()
        ),
    )
    values = VariableResults()
    for key, target in targets.items():
        values[key] = (
            times
            if target == "time"
            else np.asarray(result.array(target)).reshape(times.shape)
        )
    return values, log


def exec_archive(archive_filename, out_dir, config=None):
    """Delegate OMEX manifests, XML changes, reports, plots and logs to BioSimulators."""
    return exec_sedml_docs_in_archive(
        partial(exec_sed_doc, exec_task),
        archive_filename,
        out_dir,
        apply_xml_model_changes=True,
        config=config,
        log_level=StandardOutputErrorCapturerLevel.python,
    )
