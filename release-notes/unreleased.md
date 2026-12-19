# Unreleased

A curve can now take a fitted observable as its source and plot a formula of
its values with `readout`. In an uncertainty run, its prediction band applies
the fitted observation noise before evaluating the formula. This supports
readouts such as percent change from a specified reference. The experiment
documentation includes an example for a dimensionless ratio (#940).
