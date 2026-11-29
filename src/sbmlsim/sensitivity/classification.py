"""Classification of sensitivities and uncertainties.

The classes are the ones of the IPCS guidance for physiologically based
pharmacokinetic models; an undefined value (`NaN`) has no class (`None`), so
one undefined index does not stop the classification of the others. The
thresholds and the symbols are the ones of sbmlsim-core
(`sbmlsim_core.sensitivity.classify`, `classification_symbols` and their
lower bounds `CLASSES`), which classifies an array of values in one call
(`classify`, `classification_symbols`).

References:
    International Programme on Chemical Safety (IPCS). Characterization and
    application of physiologically based pharmacokinetic models in risk
    assessment. World Health Organization; 2010. Contract No.: 9.
"""

import importlib
from enum import StrEnum
from types import ModuleType
from typing import Literal

import numpy.typing as npt

from sbmlsim.engine import import_core

#: the kinds of a classification: of a normalized sensitivity or of an
#: uncertainty
type Kind = Literal["sensitivity", "uncertainty"]


class SensitivityClassification(StrEnum):
    """Sensitivity classification."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    NEGLIGIBLE = "negligible"


class UncertaintyClassification(StrEnum):
    """Uncertainty classification."""

    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"


def _sensitivity() -> ModuleType:
    """Get the sensitivity of sbmlsim-core, the module `sbmlsim_core.sensitivity`."""
    return importlib.import_module(f"{import_core().__name__}.sensitivity")


def classify(values: npt.ArrayLike, kind: Kind = "sensitivity") -> list[str | None]:
    """Classify every value of an array.

    Args:
        values: the values, of any shape.
        kind: `sensitivity` or `uncertainty`.

    Returns:
        The class of every value in the order of `numpy.ravel`, `None` for an
        undefined value (`NaN`).
    """
    return _sensitivity().classify(values, kind)


def classification_symbols(
    values: npt.ArrayLike, kind: Kind = "sensitivity"
) -> list[str]:
    """Get the symbol of the class of every value of an array.

    Args:
        values: the values, of any shape.
        kind: `sensitivity` or `uncertainty`.

    Returns:
        The symbol of every value in the order of `numpy.ravel`, see
        `sensitivity_classification_symbol` and
        `uncertainty_classification_symbol`.
    """
    return _sensitivity().classification_symbols(values, kind)


def sensitivity_classification(s: float) -> SensitivityClassification | None:
    """Classification of local sensitivity as per WHO IPCS guidance.

    Classification based on absolute sensitivity:

    - High: `|Si,j| >= 0.5`
    - Medium: `0.2 <= |Si,j| < 0.5`
    - Low: `0.1 <= |Si,j| < 0.2`
    - Negligible: `|Si,j| < 0.1`

    Args:
        s: the normalized sensitivity.

    Returns:
        The class, `None` for an undefined value (`NaN`).
    """
    (found,) = classify([float(s)], "sensitivity")
    return None if found is None else SensitivityClassification(found)


def sensitivity_classification_symbol(s: float) -> str:
    """Get the symbol of the class of a sensitivity.

    Args:
        s: the normalized sensitivity.

    Returns:
        The sign of the sensitivity once per class above negligible, `+++`
        for a high positive and `-` for a low negative sensitivity, empty for
        a negligible or an undefined one.
    """
    (symbol,) = classification_symbols([float(s)], "sensitivity")
    return symbol


def uncertainty_classification(u: float) -> UncertaintyClassification | None:
    """Classification of uncertainty as per WHO IPCS guidance.

    Classification based on the absolute uncertainty, `U = (P97.5 - P2.5) / P50`
    is negative for an output with a negative median, e.g. a change of the
    body weight (#311):

    - High: `|Ui,j| >= 2`
    - Medium: `0.3 <= |Ui,j| < 2`
    - Low: `0 <= |Ui,j| < 0.3`

    Args:
        u: the uncertainty.

    Returns:
        The class, `None` for an undefined value (`NaN`); an infinite value,
        e.g. of an output whose median is 0, is `HIGH`.
    """
    (found,) = classify([float(u)], "uncertainty")
    return None if found is None else UncertaintyClassification(found)


def uncertainty_classification_symbol(u: float) -> str:
    """Get the symbol of the class of an uncertainty.

    Args:
        u: the uncertainty.

    Returns:
        A star per class in angle brackets, `<***>` for a high and `<*>` for
        a low uncertainty, empty for an undefined one.
    """
    (symbol,) = classification_symbols([float(u)], "uncertainty")
    return symbol
