# Fit a PEtab problem in the browser

This page fits a [PEtab v2](petab.md) problem here, in your browser: the engine of `sbmlsim` compiles the model of the problem to WebAssembly, the optimizer runs in a web worker of this page and its simulations run on a pool of workers beside it. Nothing is uploaded anywhere, so a problem of your own never leaves your machine.

Choose one of the example problems, or upload the files of a problem of your own, and press **Fit**.

<div id="sbmlsim-petab-app"></div>

<link rel="stylesheet" href="../petab_app/app.css">
<script src="../petab_app/app.js"></script>

## What it runs

The engine is the one every simulation of `sbmlsim` runs on, [sbmlsim-core](https://matthiaskoenig.github.io/sbmlsim-core/), built for the browser: the same compiler, the same CVODE, the same optimizer and the same numbers as a fit on your machine. A fit from several starts is the default of `sbmlsim` as well, see [Parameter fitting](fitting.md); the starts are drawn from a Latin hypercube over the bounds of the parameters in the space the optimizer searches, and each is fitted by the trust region reflective least squares of the engine.

The page reports every start as it lands, with its objective, its steps, its evaluations, the simulations they took and the status the optimizer stopped with. The log-likelihood of the best start, its parameters against their nominal values and bounds, and two figures follow: the data of every observable with its prediction, and the goodness of fit of all measurements against the identity.

A fit in a browser is a demonstration and a teaching tool, not the way to fit a model you publish: it runs on the cores of one machine and has none of the analyses a fit of `sbmlsim` writes (profile likelihoods, the Fisher information, the posterior, the report). Use [`python -m sbmlsim.run fit`](run.md) for that, which runs the same engine on as many cores as you give it.

## The example problems

| Problem | What it is |
| --- | --- |
| Boehm 2014, STAT5 dimerization | A problem of the [PEtab benchmark collection](petab_benchmark.md), whose published optimum a fit from ten starts reaches. |
| Perelson 1996, HIV decay | A small problem of two states, which fits in a fraction of a second. |
| HCTZ, intravenous | The intravenous subset of the hydrochlorothiazide example of this documentation, written as PEtab v2 by `sbmlsim` itself (see [Analyses](run.md), the kind `petab`). |

The problems are the ones in `examples/petab/` of the repository, written into the page by `scripts/petab_app.py`.

## Uploading a problem

Choose every file of the problem: its `problem.yaml`, its tables and its model. The files are read in the browser and handed to the engine as they are.

The reader is PEtab v2 only. A problem of PEtab v1 is refused by name, and `petab.v2.petab1to2` converts one:

```bash
python -m petab.v2.petab1to2 path/to/problem.yaml converted/
```

A file the YAML names but the upload does not carry is reported with that name, which is the mistake an upload makes most often: selecting the YAML alone.

## The files of the app

The app is not committed: `scripts/petab_app.py` writes it into `docs/petab_app/`, which is git-ignored, and the `documentation` workflow runs the script before it builds the site.

```bash
uv run python scripts/petab_app.py            # write the files of the app
uv run python scripts/petab_app.py --check    # they are the files of the sources
```

The 10.6 MB of WebAssembly (the engine, its mathematical library, the compiler and the renderer) is a function of the installed `sbmlsim-core`, which `uv.lock` pins, so it is generated and never committed: a vendored copy would go stale on every bump of the engine. The page fetches it when a reader presses **Fit** and not when the page loads, so reading this page costs a few kilobytes.

`docs/petab_app/index.html` is the same app as a standalone page, which opens from any static server without the documentation around it.
