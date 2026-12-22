# Unreleased

A curve can now take a fitted observable as its source and plot a formula of
its values with `readout`. In an uncertainty run, its prediction band applies
the fitted observation noise before evaluating the formula. This supports
readouts such as percent change from a specified reference. The experiment
documentation includes an example for a dimensionless ratio (#940).

The parameters of a sensitivity analysis no longer ignore an id which does not
fit the model. `parameters_from_sbml` refuses an id of `exclude_ids` which is
no constant parameter, compartment or species of the model, and `set_bounds`
refuses the bounds of an id which is no parameter of the analysis; both name
every such id. Before, the first was ignored and the second logged as an
unused bounds definition, so an analysis written for an earlier version of its
model ran without saying that it no longer described it.
