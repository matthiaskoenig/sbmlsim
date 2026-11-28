# Unreleased

## Fixes

- **A unit of `define_unit` in a simulation of the engine core and in the plans of every engine.** sbmlsim 0.56.0 hands the values of a scan to the planner of sbmlsim-core, whose registry has the builtin units of pint, so a change in a unit a model or a study defines (`define_unit("IU_insulin = 0.0347 * mg")`, a change in `milliIU_insulin / minute`) failed with "the unit 'milliIU_insulin' ... is not defined", which 0.55.0 converted with pint. A request `scan/1` carries the units of `define_unit` it names (`units`, `sbmlsim.units.host_units`), the prefixed forms and the units their definitions name included, which the registry of sbmlsim-core 0.45.1 defines. A unit no request names is not given, so a definition the registry of sbmlsim-core cannot read fails only the runs which use it.
- **What sbmlsim-core 0.45.1 reads besides**: the PK of a `Custom` observable in a molar concentration (`mM`, `µM`), which failed with "a unit which the registry of this build does not read ('millimolar' ...)" since 0.56.0 (pkpdutils-core 0.7.1), and the pound and the inch (`lb`, `in`, `ft`, `oz`) with the factors of pint.

## Dependencies

- `sbmlsim-core>=0.45.1`: the field `units` of `scan/1`, which 0.45.0 does not read.
