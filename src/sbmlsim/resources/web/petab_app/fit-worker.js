// The worker a fit runs in: it reads the problem, compiles its models and runs the optimizer,
// whose simulations run on a pool of workers of its own, so the page stays responsive while a
// fit is running and the fit itself is not held up by the page.
//
// A classic worker, so `importScripts` loads the inline host of sbmlsim-core as the one script
// it is; the fit core is an ES module and comes in through a dynamic import, which a classic
// worker has.

/* eslint-env worker */

let core = null;
let fit = null;
let wasm = null;
let opened = null;
let controller = null;

/** Posts a message of a kind with its fields. */
function post(kind, fields) {
  self.postMessage({ kind, ...fields });
}

/** The bytes of a file beside this worker. */
async function wasmOf(name) {
  const answer = await fetch(new URL(name, self.location.href));
  if (!answer.ok) throw new Error(`${name} did not load (${answer.status})`);
  return new Uint8Array(await answer.arrayBuffer());
}

/** Loads the host and the fit core once. */
async function load() {
  if (core) return;
  self.importScripts(new URL("host.js", self.location.href).href);
  core = self.sbmlsimCore;
  fit = await import(new URL("fit.mjs", self.location.href).href);
  const [engine, mathlib, compiler] = await Promise.all([
    wasmOf("engine.wasm"),
    wasmOf("mathlib.wasm"),
    wasmOf("compiler.wasm"),
  ]);
  wasm = { engine, mathlib, compiler };
}

/** Opens a problem and answers with its summary. */
async function open({ files, yaml, workers }) {
  post("stage", { text: "loading the engine" });
  await load();
  if (opened) {
    await opened.close();
    opened = null;
  }
  post("stage", { text: "reading the problem and compiling its model" });
  opened = await fit.openProblem({
    core,
    wasm,
    files,
    yaml,
    ...(workers === undefined ? {} : { workers }),
  });
  post("opened", {
    summary: opened.summary,
    workers: opened.workers,
    fallback: opened.fallback,
  });
}

/** Fits the open problem, reporting as it goes, and answers with the result and its figures. */
async function run({ starts, seed, maxSeconds, files }) {
  if (!opened) throw new Error("no problem is open");
  controller = new AbortController();
  const done = await fit.fitProblem({
    problem: opened.problem,
    starts,
    seed,
    ...(maxSeconds ? { maxSeconds } : {}),
    signal: controller.signal,
    onProgress: (event) => post("progress", { event }),
  });
  controller = null;
  if (!done.best) {
    post("done", { result: { ...done, evaluation: null, figures: [] } });
    return;
  }
  post("stage", { text: "evaluating the optimum" });
  const evaluation = await opened.problem.evaluate(done.best.x);
  const figures = fit.fitFigures({ files, evaluation, summary: opened.summary });
  post("done", {
    result: {
      best: done.best,
      runs: done.runs,
      stopped: done.stopped,
      seconds: done.seconds,
      evaluation: {
        llh: evaluation.llh,
        chi2: evaluation.chi2,
        logPrior: evaluation.logPrior,
        unnormLogPosterior: evaluation.unnormLogPosterior,
        failures: evaluation.failures,
        simulationTable: evaluation.simulationTable,
      },
      figures,
    },
  });
}

self.onmessage = async (message) => {
  const { kind } = message.data;
  try {
    if (kind === "open") await open(message.data);
    else if (kind === "fit") await run(message.data);
    else if (kind === "cancel") controller?.abort();
    else if (kind === "close") {
      await opened?.close();
      opened = null;
      post("closed", {});
    } else throw new Error(`the worker does not know the message ${kind}`);
  } catch (error) {
    controller = null;
    post("failed", { message: error?.message ?? String(error), on: kind });
  }
};
