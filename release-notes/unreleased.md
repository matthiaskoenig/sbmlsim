# Unreleased

A curve can now take a fitted observable as its source and plot a formula of
its values with `readout`. In an uncertainty run, its prediction band applies
the fitted observation noise before evaluating the formula. This supports
readouts such as percent change from a specified reference. The experiment
documentation includes an example for a dimensionless ratio (#940).

`trial_power` estimates power and its Monte Carlo standard error for paired
and independent two-arm studies of a scalar endpoint. It supports superiority
and non-inferiority at fixed model parameters (#380).

`bioequivalence_power` estimates how often AUC and peak concentration both meet
the specified treatment/reference ratio limits in the same virtual trial (#1034).
