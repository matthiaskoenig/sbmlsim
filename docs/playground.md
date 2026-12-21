# Simulate SBML in the browser

The [scratchpad on the home page](index.md#try-a-simulation) runs Python locally with Pyodide. The worker loads the sbmlsim wheel built from this checkout. The WebAssembly version of sbmlsim-core compiles SBML, plans the scan and integrates the model. The resulting `ScanResult` contains the solver output. No simulation server is involved.

## Try the examples

- **Repressilator.** Change `end=200` to `end=400` to see more cycles. Hover over the curves to compare the three protein amounts at one time.
- **Midazolam doses.** Change the list of times in `Change` or the amount in `Q(7.5, "mg")`. Compare the venous concentrations of midazolam and its metabolite in nanomolar units. The example uses hours for the dosing schedule and converts the model's minutes back to hours for display.
- **Dose scan.** Edit the doses in milligrams. A `Dimension` varies the oral dose, and each label identifies a separate simulation of the same model.
- **PEtab fit.** Compare the nominal and fitted log likelihoods in **Console**. Raise `max_iterations` from 2 to 10 to give the optimizer more time.

Use **Full screen** for more room. **Live** reruns the cell after an edit. Turn it off to run manually with **Run** or ++ctrl+enter++. **Reset** restores the selected example. Each run starts with a fresh Python namespace. The worker reuses the compiled model when the XML is unchanged.

## Open your own model

Choose **Open SBML** and select a self-contained UTF-8 SBML file of up to 5 MiB. The editor receives the XML as `uploaded_sbml`. The template lists the species in **Console** and starts with up to four species. Edit `selections` to request different identifiers. For example, `["S"]` selects the amount of the species S and `["[S]"]` its concentration. For a model without species, the template selects up to four rule targets instead. Adjust the time interval in the time unit of the model.

The upload control reads the document locally. Only run code you trust. Like other code running in a browser, Python in the worker can access the network. Flatten external model dependencies before importing. If the compiler cannot simulate a construct, the scratchpad displays the error.

## How results reach the chart

Call `result = await simulate_sbml(sbml, simulation, selections=["S"])` using `simulate_sbml` from `sbmlsim.browser`. Pass an XML string or a Python path and a [Simulation](simulation.md) or single-model [Scan](scans.md). Use a uniform grid with `steps` for scans. The asynchronous call returns the same type of [result](simulation.md) on desktop Python, where the native sbmlsim-core bindings execute the request. The browser adapter uses a scalar absolute tolerance of 1e-12 and the shared integrator defaults. The desktop `Simulator` also supports state-specific tolerances.

The editor shows the XML in `sbml`, captures printed text in **Console** and renders the time courses in `result`. Set `title` to name the figure. Outputs are grouped by unit. Use `result.to({...})` to convert units before plotting. **Table** shows the same values with the label of each series. Scientific Python runs in the worker, and the page renders the interactive plots in JavaScript.

The browser profile includes NumPy, pandas, xarray and Pint. It supports self-contained models, deterministic time courses, dose changes and single-model parameter scans and in-memory PEtab v2 problems. Use the [desktop installation](installation.md) for multi-model projects, native report generation or file-based workflows.

## Evaluate and fit a PEtab problem

Choose **PEtab fit** to run the [Perelson example](https://doi.org/10.1126/science.271.5255.1582) locally. The example loads a dictionary called `files` mapping relative filenames to the text of the YAML, SBML and TSV files. Replace that dictionary to work with your own [PEtab v2 problem](petab.md). For an entry file other than `problem.yaml`, pass its relative name as `yaml=` to both functions.

The example uses two functions from `sbmlsim.browser`.

1. Run `nominal = await evaluate_petab(files)` to compute the log likelihood at the nominal parameters.
2. Run `fit = await fit_petab(files, max_iterations=2)` to estimate the parameters. The values in `fit.x` follow the order of `fit.parameters`.
3. Run `fitted = await evaluate_petab(files, x=fit.x)` and compare `fitted.llh` with `nominal.llh`.

The trust region solver starts from nominal parameter values. The short run stops at the iteration limit (`MaxIter`) and improves the log likelihood from about -432.04 to -232.66. Inspect `fitted.simulation_table` for the TSV simulation table and `fitted.failures` for any simulation errors. The same calls run in desktop Python with the native engine.

## Build the scratchpad locally

From the repository root with the development dependencies installed, build the documentation, then add the browser assets. A clean documentation build removes previously generated assets.

```bash
uv run --extra dev zensical build --clean
npm ci --prefix scripts/playground --ignore-scripts
node scripts/playground/build.mjs site/playground
uv run --extra dev python scripts/build_playground.py
python -m http.server 8792 --bind 127.0.0.1 --directory site
```

Open [the local site](http://127.0.0.1:8792/). The builder checks Pyodide and sbmlsim-core archives against SHA-512 digests and verifies the dependency wheels against their locks. The Python 3.14 Pyodide distribution supplies the compatible scientific wheels. Its package versions can differ from desktop Python. For a browser check with Chrome installed, run `npm test --prefix scripts/playground -- http://127.0.0.1:8792/` in a second terminal.
