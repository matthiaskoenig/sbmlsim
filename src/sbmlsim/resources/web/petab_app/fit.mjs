// The fit core of the PEtab app: it opens a PEtab v2 problem with the inline host of
// sbmlsim-core and fits it, and knows nothing of the DOM, so the page, a worker and a test all
// drive the same code.
//
// The entry points of the host come in as `core`, the object the inline build defines
// (`sbmlsimCore`), so a test passes the built asset the page is served with and nothing here
// reaches for a global.
//
// The starts are fitted one at a time rather than through `fit({ starts: n })`, which runs them
// concurrently: `onStep` of the host carries no cost, so a concurrent fit can report nothing but
// step counts until every start lands near the end. One start's jacobian is one simulation per
// condition times its parameters, which already fills the pool at the size of these problems, so
// fitting in sequence costs little and lets every start be reported as it finishes.

/** The statuses of a run which reached a tolerance of its own, not a stop from outside. */
export const CONVERGED = new Set([
  "SolverConverged",
  "RelativeCostTolerance",
  "RelativeParamTolerance",
  "RelativeCostAndParamTolerance",
]);

/** The keys of a PEtab YAML which name the files of a problem. */
const FILE_KEYS = [
  "model_files",
  "measurement_files",
  "observable_files",
  "parameter_files",
  "condition_files",
  "experiment_files",
  "mapping_files",
];

/**
 * Whether a run stopped at a tolerance of its own.
 *
 * @param {string} status the `status` of a run
 * @returns {boolean} true when the optimizer converged
 */
export function isConverged(status) {
  return CONVERGED.has(status);
}

/** The name of the YAML of a file set, as the host finds it. */
function yamlName(files, given) {
  if (given) return given;
  const names = Object.keys(files).filter((name) => /\.ya?ml$/i.test(name));
  if (names.length === 1) return names[0];
  if (names.length === 0) throw new Error("the problem has no YAML file: a PEtab problem is entered by its problem.yaml");
  const problem = names.find((name) => /(^|\/)problem\.ya?ml$/i.test(name));
  if (problem) return problem;
  throw new Error(`the upload has ${names.length} YAML files and none is problem.yaml: ${names.join(", ")}`);
}

/**
 * Refuses a problem this app cannot read, before anything is compiled.
 *
 * PEtab v1 is refused by name rather than read as v2, which would answer with numbers that
 * are not the problem's, and a file the YAML names but the upload does not carry is reported
 * with that name, which is the mistake an upload makes most often.
 *
 * @param {Record<string, string>} files the problem, by file name
 * @param {string} yaml the name of its YAML
 */
function checkProblem(files, yaml) {
  const text = files[yaml];
  if (typeof text !== "string") throw new Error(`the problem has no ${yaml}`);
  const version = /^\s*format_version\s*:\s*['"]?(\d+)/m.exec(text);
  if (version && version[1] === "1") {
    throw new Error(
      "this is a PEtab v1 problem and the engine reads PEtab v2: convert it first" +
        " (petab.v2.petab1to2, or `python -m petab.v2.petab1to2`), then upload the converted problem",
    );
  }
  const quoted = /["']?([\w./-]+\.(?:tsv|xml|sbml|ya?ml))["']?/g;
  for (const key of FILE_KEYS) {
    const block = new RegExp(`^\\s*${key}\\s*:([\\s\\S]*?)(?=^\\S|$)`, "m").exec(text);
    if (!block) continue;
    for (const match of block[1].matchAll(quoted)) {
      const name = match[1].split("/").pop();
      if (!(name in files) && !(match[1] in files)) {
        throw new Error(`the problem names ${match[1]} in ${key}, and the upload has no such file`);
      }
    }
  }
}

/** The summary of a problem the page shows before a fit. */
export function problemSummary(problem) {
  return {
    models: [...problem.models],
    measurements: problem.nMeasurements,
    simulations: problem.nSimulations,
    parameters: problem.parameters.map((id, k) => ({
      id,
      nominal: problem.nominal[k],
      lower: problem.lower[k],
      upper: problem.upper[k],
    })),
  };
}

/**
 * Opens a PEtab v2 problem on a pool of workers, or on one worker where no pool can be made.
 *
 * @param {object} options
 * @param {object} options.core the inline host of sbmlsim-core (`sbmlsimCore`)
 * @param {{engine: BufferSource, mathlib: BufferSource, compiler: BufferSource}} options.wasm
 * @param {Record<string, string>} options.files the problem, by file name
 * @param {string} [options.yaml] the name of its YAML, found among the files without
 * @param {number} [options.workers] the workers of the pool
 * @param {() => Worker} [options.createWorker] how a worker is made
 * @returns {Promise<object>} the problem, its summary, the workers it runs on, the reason of a
 *   fallback (`fallback`, `null` with a pool), and `close`
 */
export async function openProblem({ core, wasm, files, yaml, workers, createWorker }) {
  const name = yamlName(files, yaml);
  checkProblem(files, name);
  const compiler = await core.createCompiler({ compiler: wasm.compiler });
  let pool = null;
  let runtime = null;
  let fallback = null;
  try {
    pool = await core.createPool({
      engine: wasm.engine,
      mathlib: wasm.mathlib,
      ...(workers === undefined ? {} : { workers }),
      ...(createWorker === undefined ? {} : { createWorker }),
    });
  } catch (error) {
    // a browser which does not let a worker start a worker: the problem then simulates on this
    // thread, which is the fit worker and not the page, so the page stays responsive either way
    fallback = `one worker: this browser did not allow a pool (${error.message})`;
    runtime = await core.createRuntime({ engine: wasm.engine, mathlib: wasm.mathlib });
  }
  let problem;
  try {
    problem = await core.openPetab({
      compiler,
      ...(pool ? { pool } : { runtime }),
      files,
      yaml: name,
    });
  } catch (error) {
    if (pool) await pool.close();
    throw error;
  }
  return {
    problem,
    summary: problemSummary(problem),
    workers: pool ? pool.size : 1,
    fallback,
    async close() {
      problem.close();
      if (pool) await pool.close();
    },
  };
}

/**
 * Fits a problem from several starts, one at a time, reporting each as it lands.
 *
 * @param {object} options
 * @param {object} options.problem the problem of `openProblem`
 * @param {number|ArrayLike<number>[]} [options.starts] the starts, or their number (10)
 * @param {number} [options.seed] the seed the starts are drawn with (0)
 * @param {number} [options.maxSeconds] the time every start may take
 * @param {AbortSignal} [options.signal] stops the fits at their next step
 * @param {(event: object) => void} [options.onProgress] called with `{kind: "step"|"run", ...}`
 * @returns {Promise<{best: object, runs: object[], stopped: boolean, seconds: number}>}
 */
export async function fitProblem({ problem, starts = 10, seed = 0, maxSeconds, signal, onProgress }) {
  const points = problem.starts(starts, seed);
  const began = performance.now();
  const runs = [];
  let best = null;
  let stopped = false;
  for (let k = 0; k < points.length; k += 1) {
    const elapsed = (performance.now() - began) / 1000;
    if (signal?.aborted || (maxSeconds !== undefined && elapsed >= maxSeconds)) {
      stopped = true;
    }
    const left = maxSeconds === undefined ? undefined : Math.max(0, maxSeconds - elapsed);
    const done = await problem.fit({
      starts: [points[k]],
      seed,
      ...(left === undefined ? {} : { maxSeconds: left }),
      ...(signal === undefined ? {} : { signal }),
      onStep: (step) => onProgress?.({ kind: "step", start: k, of: points.length, ...step }),
    });
    const run = { ...done, index: k, converged: isConverged(done.status) };
    runs.push(run);
    if (!best || run.objective < best.objective || Number.isNaN(best.objective)) best = run;
    onProgress?.({
      kind: "run",
      start: k,
      of: points.length,
      run,
      best,
      seconds: (performance.now() - began) / 1000,
    });
    if (signal?.aborted) stopped = true;
    if (maxSeconds !== undefined && (performance.now() - began) / 1000 >= maxSeconds) stopped = true;
    if (stopped) break;
  }
  return { best, runs, stopped, seconds: (performance.now() - began) / 1000 };
}
