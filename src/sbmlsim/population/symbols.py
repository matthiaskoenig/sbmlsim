"""The reserved symbols of a compiled population, standard library only.

The formulas of a compiled population read the standard normal score of a
coordinate, `score_<k>`, and the flag of an optional knob, `known_<knob>`,
which no knob id may take. The formulas of the scalars of a population panel
(`sbmlsim.simulator.formula.scalar_tree`) read the flags too, so the symbols
live here, where both import them without loading the population.
"""

from typing import Final

#: the reserved symbol of the standard normal score of a coordinate, formatted
#: with the index of the coordinate
SCORE_SYMBOL: Final = "score_{}"

#: the reserved symbol of the known value of a measured quantity, formatted
#: with its name
KNOWN_SYMBOL: Final = "known_{}"

#: the prefix of a score, `score_`
SCORE_PREFIX: Final = SCORE_SYMBOL.removesuffix("{}")

#: the prefix of the flag of an optional knob, `known_`
KNOWN_PREFIX: Final = KNOWN_SYMBOL.removesuffix("{}")

#: the prefixes no knob id and no name of a draw may take
RESERVED_PREFIXES: Final = (SCORE_PREFIX, KNOWN_PREFIX)
