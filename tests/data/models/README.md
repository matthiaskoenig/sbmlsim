# The models of the tests

## machine_perfusion_liver_flat.xml.gz

The liver of a normothermic machine perfusion: 839 species, 1007 reactions, 570 parameters, 387 rules and 43 compartments in 2.6 MB (compressed with `gzip -9n`, 0.1 MB, so the frozen record of `scripts/scan_fixtures.py`, which reads every `.xml` of the tests, does not see it), the time in minutes. `tests/simulator/test_fold_chain.py` simulates its flow study with medium changes, the fold of a large model with formulas at its changes. It was the large model of the benchmark of the engines up to sbmlsim 0.59, which sbmlsim-compare measures now.

Its source is `pkdb_models/misc/machine_perfusion/models/output/models/machine_perfusion_liver_flat.xml` of [matthiaskoenig/pkdb_models](https://github.com/matthiaskoenig/pkdb_models) at `a509edcd5`, prepared with `sbmlsim.webapp.compile.prepare_sbml`: the model is flattened and its `distrib` annotations are removed, which the compiler of sbmlsim-core requires (`required package is not supported (distrib)`) and which no math of this model reads.

Regenerate it with:

```bash
python -c "
from pathlib import Path
from sbmlsim.webapp.compile import prepare_sbml
src = Path('<pkdb_models>/pkdb_models/misc/machine_perfusion/models/output/models/machine_perfusion_liver_flat.xml')
out = Path('tests/data/models/machine_perfusion_liver_flat.xml')
out.write_text(prepare_sbml(src.read_text(encoding='utf-8'), base_path=src.parent), encoding='utf-8')
"
gzip -9n tests/data/models/machine_perfusion_liver_flat.xml
```
