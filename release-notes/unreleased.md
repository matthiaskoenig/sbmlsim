# Unreleased

A quick run of a polynomial chaos expansion no longer fails on its size. With
`SBMLSIM_SENSITIVITY_N` set below the points which the additive basis of its
degree needs over its parameters (`2 (1 + degree d)` points for `d`
parameters), `ChaosAnalysis` samples those points instead and logs a warning;
before, a quick run of 16 points failed for every model with more than one
parameter. `least_points` of `sbmlsim.sensitivity.chaos` gives the number.
