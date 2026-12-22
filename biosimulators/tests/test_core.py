"""Test advertised algorithms and strict SED-ML execution."""

import json

import pytest
from biosimulators_utils.sedml.data_model import Algorithm, AlgorithmParameterChange
from biosimulators_utils.utils.identifiers_org import get_identifiers_org_namespaces
from core import CVODE, TOLERANCES, integrator_settings
from kisao import AlgorithmSubstitutionPolicy, Kisao
from kisao.exceptions import AlgorithmCannotBeSubstitutedException
from release import TEMPLATE


def test_capabilities_match_adapter():
    """The registered parameter identifiers and defaults must match actual runs."""
    (algorithm,) = json.loads(TEMPLATE.read_text())["algorithms"]
    assert algorithm["kisaoId"]["id"] == CVODE
    settings = integrator_settings(Algorithm(CVODE), AlgorithmSubstitutionPolicy.NONE)
    assert {p["kisaoId"]["id"]: p["id"] for p in algorithm["parameters"]} == TOLERANCES
    assert {p["id"]: float(p["value"]) for p in algorithm["parameters"]} == settings


def test_strict_algorithm_policy():
    """No substitution or silently ignored parameter under the NONE policy."""
    with pytest.raises(AlgorithmCannotBeSubstitutedException):
        integrator_settings(
            Algorithm("KISAO_0000030"), AlgorithmSubstitutionPolicy.NONE
        )
    algorithm = Algorithm(CVODE, [AlgorithmParameterChange("KISAO_0000467", "1")])
    with pytest.raises(ValueError, match="Unsupported CVODE parameter"):
        integrator_settings(algorithm, AlgorithmSubstitutionPolicy.NONE)


@pytest.mark.parametrize("value", ["nan", "inf", "-1", "0"])
def test_invalid_tolerance(value):
    """Reject invalid solver tolerances before starting the simulation."""
    algorithm = Algorithm(CVODE, [AlgorithmParameterChange("KISAO_0000209", value)])
    with pytest.raises(ValueError, match="relative_tolerance"):
        integrator_settings(algorithm, AlgorithmSubstitutionPolicy.NONE)


def test_installed_package_data():
    """Both upstream libraries must load their data with modern setuptools."""
    ontology = Kisao()
    assert ontology.get_term_id(ontology.get_term(CVODE)) == CVODE
    assert "doi" in get_identifiers_org_namespaces()
