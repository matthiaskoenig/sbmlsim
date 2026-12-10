"""Package for parameter fitting and parameter optimization.

A fit is defined as an `OptimizationProblem` and run with
`sbmlsim.fit.runner.run_optimization`, which returns the fitted parameters as
`ParameterSets`. Reporting is separate: `sbmlsim.fit.report.FitReport` creates
the figures and the reports from the problem, the `FitSettings` and one or more
parameter sets. `sbmlsim.fit.identifiability.profile_likelihood` analyses
how well the data determines the fitted parameters.

For additional resources see for instance
https://petab.readthedocs.io/en/latest/index.html
https://pyabc.readthedocs.io/en/latest/index.html
"""

from .error_model import ErrorModel
from .metrics import FitMetrics
from .objects import (
    FitData,
    FitMapping,
    FitMappingCollection,
    FitParameter,
    MappingKind,
    MappingMetaData,
    NoiseDistribution,
    NoiseFitParameter,
    NoiseModel,
    NoiseParameter,
)
from .options import FitSettings
from .parameters import ParameterSet, ParameterSets

__all__ = [
    "ErrorModel",
    "FitData",
    "FitMapping",
    "FitMappingCollection",
    "FitMetrics",
    "FitParameter",
    "FitSettings",
    "MappingKind",
    "MappingMetaData",
    "NoiseDistribution",
    "NoiseFitParameter",
    "NoiseModel",
    "NoiseParameter",
    "ParameterSet",
    "ParameterSets",
]
