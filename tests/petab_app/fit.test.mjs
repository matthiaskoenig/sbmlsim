// The fit core of the PEtab app (`fit.mjs` of the web sources): it opens a PEtab v2 problem
// with the inline host of sbmlsim-core, draws the starts, fits them one at a time and reports
// each as it lands.
//
// It runs against the files the build writes (`scripts/petab_app.py`), which are the files the
// page is served with, so what is tested here is what a reader runs. Without them the tests
// skip and say which command writes them.

import assert from "node:assert/strict";
import { existsSync, readFileSync, readdirSync } from "node:fs";
import path from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";
import vm from "node:vm";
import { Worker } from "node:worker_threads";
import { before, describe, it } from "node:test";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.join(HERE, "..", "..");
// the files of the app, written by `scripts/petab_app.py`: the ones of the documentation, or
// the ones a run of the test suite wrote into a directory of its own (`tests/petab_app/test_js.py`)
const ASSETS = process.env.SBMLSIM_PETAB_APP_ASSETS || path.join(ROOT, "docs", "petab_app");
const SOURCE = path.join(ROOT, "src", "sbmlsim", "resources", "web", "petab_app");

const ready = existsSync(path.join(ASSETS, "host.js")) && existsSync(path.join(SOURCE, "fit.mjs"));
const why = "run `uv run python scripts/petab_app.py` first";

let core;
let fit;
let wasm;

/** The example problem of a key, as the app hands its files to the core. */
function example(id) {
  return JSON.parse(readFileSync(path.join(ASSETS, "examples", `${id}.json`), "utf8"));
}

describe("the fit core of the PEtab app", { skip: ready ? false : why }, () => {
  before(async () => {
    const script = readFileSync(path.join(ASSETS, "host.js"), "utf8");
    const context = {
      globalThis: undefined,
      console,
      performance,
      TextEncoder,
      TextDecoder,
      WebAssembly,
      URL,
      Worker,
      // the host yields to its host between the steps of a fit, and measures its own clock
      setTimeout,
      clearTimeout,
      queueMicrotask,
      AbortController,
      Error,
      // the renderer seeds its own ids
      crypto,
    };
    context.globalThis = context;
    vm.createContext(context);
    new vm.Script(script).runInContext(context);
    core = context.sbmlsimCore;
    // an absolute path of windows is no URL for the loader of modules of node,
    // whose drive letter it reads as a scheme ("protocol 'd:'")
    fit = await import(pathToFileURL(path.join(SOURCE, "fit.mjs")).href);
    wasm = {
      engine: readFileSync(path.join(ASSETS, "engine.wasm")),
      mathlib: readFileSync(path.join(ASSETS, "mathlib.wasm")),
      compiler: readFileSync(path.join(ASSETS, "compiler.wasm")),
    };
  });

  /** Opens an example with a pool of `workers` workers made by node's. */
  async function open(id, workers = 2) {
    const { files } = example(id);
    return fit.openProblem({
      core,
      wasm,
      files,
      workers,
      createWorker: () => new Worker(core.WORKER_SOURCE, { eval: true }),
    });
  }

  it("reads the problem and reports what it holds", async () => {
    const opened = await open("hctz_iv");
    try {
      assert.equal(opened.workers, 2);
      assert.equal(opened.summary.parameters.length, 3);
      assert.equal(opened.summary.measurements, 11);
      // `Array.from` of this realm: the values come from the host, whose arrays have the
      // prototype of its own realm, which a strict deep equality compares
      assert.deepEqual(Array.from(opened.summary.parameters, (p) => p.id), [
        "Ka_dis_hctz",
        "GU__HCTZABS_k",
        "KI__HCTZEX_k",
      ]);
    } finally {
      await opened.close();
    }
  });

  it("fits the starts one at a time and reports every one as it lands", async () => {
    const opened = await open("hctz_iv");
    const progress = [];
    try {
      const done = await fit.fitProblem({
        ...opened,
        starts: 2,
        seed: 7,
        onProgress: (event) => progress.push(event),
      });
      assert.equal(done.runs.length, 2);
      assert.equal(done.stopped, false);
      // every run is reported before the fit resolves, and the llh beats the nominal -10.1238
      const landed = progress.filter((event) => event.kind === "run");
      assert.equal(landed.length, 2);
      const steps = progress.filter((event) => event.kind === "step");
      assert.ok(steps.length > 0);
      // the start of a step is the start of this fit and not the index within the one start
      // the call was given, which is always 0: a page which reads it counts up to the last
      assert.deepEqual([...new Set(steps.map((event) => event.start))].toSorted(), [0, 1]);
      assert.ok(steps.every((event) => event.of === 2));
      assert.ok(-done.best.objective > -10.1238, `llh ${-done.best.objective}`);
      for (const run of done.runs) assert.ok(fit.CONVERGED.has(run.status), run.status);
    } finally {
      await opened.close();
    }
  });

  it("stops on an aborted signal and still carries the best point", async () => {
    const opened = await open("hctz_iv", 1);
    try {
      const controller = new AbortController();
      controller.abort();
      const done = await fit.fitProblem({ ...opened, starts: 1, seed: 1, signal: controller.signal });
      assert.equal(done.stopped, true);
      assert.ok(Number.isFinite(done.best.objective));
      assert.equal(done.best.x.length, 3);
    } finally {
      await opened.close();
    }
  });

  it("falls back to one worker when no pool can be made", async () => {
    const { files } = example("perelson");
    const opened = await fit.openProblem({
      core,
      wasm,
      files,
      workers: 4,
      createWorker: () => {
        throw new Error("nested workers are not allowed here");
      },
    });
    try {
      assert.equal(opened.workers, 1);
      assert.match(opened.fallback, /worker/i);
    } finally {
      await opened.close();
    }
  });

  it("refuses a problem of PEtab v1 by name", async () => {
    const { files } = example("perelson");
    const v1 = { ...files };
    const name = Object.keys(v1).find((key) => key.endsWith(".yaml"));
    v1[name] = v1[name].replace(/format_version:.*/m, "format_version: 1.0.0");
    await assert.rejects(
      fit.openProblem({ core, wasm, files: v1, workers: 1, createWorker: () => new Worker(core.WORKER_SOURCE, { eval: true }) }),
      /petab1to2/,
    );
  });

  it("names every file a problem is missing, before anything is compiled", async () => {
    // the mistake an upload makes most often is selecting the YAML alone, so the files it
    // names are checked here and not left to the message of the engine, which stops at the
    // first one and only after it has read and compiled what it could
    const { files } = example("perelson");
    for (const name of ["measurements.tsv", "model.xml", "parameters.tsv", "observables.tsv"]) {
      const short = { ...files };
      assert.ok(name in short, name);
      delete short[name];
      await assert.rejects(
        fit.openProblem({ core, wasm, files: short, workers: 1, createWorker: () => new Worker(core.WORKER_SOURCE, { eval: true }) }),
        (error) =>
          error.message.includes(name) && error.message.includes("the upload has no such file"),
        `${name} is not reported by the check of the files`,
      );
    }
    // the YAML alone names all four of them
    const alone = { "problem.yaml": files["problem.yaml"] };
    await assert.rejects(
      fit.openProblem({ core, wasm, files: alone, workers: 1, createWorker: () => new Worker(core.WORKER_SOURCE, { eval: true }) }),
      /the upload has no such file/,
    );
  });

  it("reports the message of an SBML which does not compile", async () => {
    // a truncated upload, which is the way a model arrives broken in practice
    const { files } = example("perelson");
    const broken = { ...files };
    const model = Object.keys(broken).find((key) => key.endsWith(".xml"));
    broken[model] = broken[model].slice(0, Math.floor(broken[model].length / 2));
    await assert.rejects(
      fit.openProblem({ core, wasm, files: broken, workers: 1, createWorker: () => new Worker(core.WORKER_SOURCE, { eval: true }) }),
      (error) => typeof error.message === "string" && error.message.length > 0,
    );
  });

  it("builds the figures of a fit, and the renderer draws every one", async () => {
    // the app draws with the renderer of sbmlsim-core, so a spec it would refuse is a bug here
    // and not in the page: this renders each one and reads the elements back out of the SVG
    const plot = await core.loadPlot(readFileSync(path.join(ASSETS, "plot.wasm")));
    const opened = await open("boehm", 1);
    try {
      const evaluation = await opened.problem.evaluate();
      const figures = fit.fitFigures({
        files: example("boehm").files,
        evaluation,
        summary: opened.summary,
      });
      assert.deepEqual(
        figures.map((figure) => figure.key),
        ["timecourse", "goodness"],
      );
      for (const figure of figures) {
        assert.equal(figure.spec.contract, "figure/1");
        assert.ok(figure.title, figure.key);
        const svg = plot.render(figure.spec);
        assert.match(svg, /^<svg/);
        assert.ok(svg.includes("data-element"), `${figure.key} drew no element`);
      }
      // one plot per observable of the problem, and the measured points of each are its rows
      const course = figures[0].spec;
      assert.equal(course.plots.length, 3);
      const measured = course.plots[0].elements.find((e) => e.id.endsWith("data"));
      assert.equal(measured.y.length, 16);
      assert.equal(measured.style.line.type, "none");
      // the goodness of fit carries the identity line and a series per observable
      const goodness = figures[1].spec.plots[0].elements;
      assert.equal(goodness.filter((e) => e.kind === "curve").length, 4);
      assert.ok(goodness.some((e) => e.id === "identity"));
    } finally {
      await opened.close();
    }
  });

  it("every example of the app opens and evaluates", async () => {
    // the ids of the index, which is what fills the dropdown of the page
    const index = JSON.parse(readFileSync(path.join(ASSETS, "examples", "index.json"), "utf8"));
    const ids = index.map((entry) => entry.id);
    assert.ok(ids.length >= 3);
    assert.deepEqual(
      ids.toSorted(),
      readdirSync(path.join(ASSETS, "examples"))
        .filter((name) => name !== "index.json")
        .map((name) => name.replace(/\.json$/, ""))
        .toSorted(),
      "the index names every example which is served",
    );
    for (const id of ids) {
      const opened = await open(id, 1);
      try {
        const evaluation = await opened.problem.evaluate();
        assert.ok(Number.isFinite(evaluation.llh), `${id}: llh ${evaluation.llh}`);
      } finally {
        await opened.close();
      }
    }
  });
});
