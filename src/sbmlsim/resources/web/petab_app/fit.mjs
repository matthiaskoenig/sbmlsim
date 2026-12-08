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
  // the files of the YAML are read by walking its lines and not with one regular expression
  // over the block of a key: a key holds a list (`parameter_files:` and its `- parameters.tsv`)
  // or a mapping (`model_files:` and the `location:` of every model), and both belong to the
  // last key which began at the left margin
  const named = /["']?([\w./-]+\.(?:tsv|xml|sbml|ya?ml))["']?/g;
  let key = null;
  for (const line of text.split(/\r?\n/)) {
    const begins = /^([A-Za-z_]\w*)\s*:/.exec(line);
    if (begins) key = FILE_KEYS.includes(begins[1]) ? begins[1] : null;
    if (!key) continue;
    for (const match of line.matchAll(named)) {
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
  // the workers of the pool come from the source the inline build embeds, so the page serves
  // no worker file of the engine's own
  const spawn = createWorker ?? core.blobWorkers();
  let pool = null;
  let runtime = null;
  let fallback = null;
  try {
    // one worker is made here and stopped again, before the pool: a pool makes its workers at
    // the first simulation it runs, so a browser which does not let a worker start a worker
    // would answer a pool of eight and then fail in the middle of the fit
    const probe = spawn();
    try {
      await Promise.resolve(probe.terminate?.());
    } catch {
      // a worker which will not stop is no reason to refuse the pool
    }
    pool = await core.createPool({
      engine: wasm.engine,
      mathlib: wasm.mathlib,
      createWorker: spawn,
      ...(workers === undefined ? {} : { workers }),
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
      // the step of the host carries a `start` of its own, the index within the starts of its
      // own call, which is always 0 here: one start is one call. It is spread first, so the
      // start of the event is the one of this fit and the page counts up to the last.
      onStep: (step) => onProgress?.({ ...step, kind: "step", start: k, of: points.length }),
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

// The figures of a fit. The app draws with the renderer of sbmlsim-core, as every other figure
// of sbmlsim does, so what is built here is a `figure/1` spec and nothing is drawn by hand.

/** The colours of the figures, the cycle of the renderer. */
const COLORS = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b", "#e377c2", "#7f7f7f"];

/** A table of tab separated text as rows of objects. */
function table(text) {
  const lines = text.trim().split(/\r?\n/);
  const head = lines[0].split("\t").map((name) => name.trim());
  return lines.slice(1).map((line) => {
    const cells = line.split("\t");
    const row = {};
    head.forEach((name, k) => {
      row[name] = cells[k];
    });
    return row;
  });
}

/** The measurements of a problem, in the order the engine reports its simulations in. */
function measurements(files) {
  const name = Object.keys(files).find((key) => /(^|\/)measurements?[\w-]*\.tsv$/i.test(key));
  if (!name) throw new Error("the problem has no measurement table");
  return table(files[name]).map((row) => ({
    observable: row.observableId,
    experiment: row.experimentId,
    time: Number(row.time),
    value: Number(row.measurement),
  }));
}

/** Whether every value of a series is above zero, which a log axis needs. */
function positive(values) {
  return values.length > 0 && values.every((value) => Number.isFinite(value) && value > 0);
}

/**
 * The figures of an evaluated fit: the data with its prediction over time, and the goodness of fit.
 *
 * The predictions come from the simulation table of the evaluation, whose rows are the rows of
 * the measurement table in their order, so measured and predicted are read off together.
 *
 * @param {object} options
 * @param {Record<string, string>} options.files the problem, by file name
 * @param {object} options.evaluation the answer of `problem.evaluate(x)`
 * @param {object} [options.summary] the summary of `openProblem`
 * @returns {{key: string, title: string, spec: object}[]} the figures, timecourse first
 */
export function fitFigures({ files, evaluation, summary }) {
  const rows = measurements(files);
  const predicted = Array.from(evaluation.simulated);
  if (predicted.length !== rows.length) {
    throw new Error(
      `the evaluation has ${predicted.length} values and the measurement table ${rows.length} rows`,
    );
  }
  const observables = [...new Set(rows.map((row) => row.observable))];
  const byObservable = observables.map((id) => {
    const index = rows.map((row, k) => [row, k]).filter(([row]) => row.observable === id);
    return {
      id,
      time: index.map(([row]) => row.time),
      measured: index.map(([row]) => row.value),
      predicted: index.map(([, k]) => predicted[k]),
    };
  });

  const columns = Math.min(3, observables.length);
  const course = {
    contract: "figure/1",
    width: 320 * columns,
    height: 260 * Math.ceil(observables.length / columns),
    grid: { rows: Math.ceil(observables.length / columns), columns },
    plots: byObservable.map((series, k) => ({
      id: series.id,
      row: Math.floor(k / columns),
      column: k % columns,
      title: series.id,
      x: { label: "time" },
      y: {
        label: series.id,
        scale: positive([...series.measured, ...series.predicted]) ? "log" : "linear",
      },
      elements: [
        {
          id: `${series.id}.data`,
          kind: "curve",
          label: "measured",
          x: series.time,
          y: series.measured,
          style: { color: "#000000", line: { type: "none" }, marker: { type: "circle" } },
        },
        {
          id: `${series.id}.fit`,
          kind: "curve",
          label: "predicted",
          x: series.time,
          y: series.predicted,
          style: { color: COLORS[k % COLORS.length], marker: { type: "none" } },
        },
      ],
    })),
    title: "The data of the problem and its prediction at the fitted parameters",
  };

  const finite = rows
    .map((row, k) => [row.value, predicted[k]])
    .filter(([a, b]) => Number.isFinite(a) && Number.isFinite(b));
  const all = finite.flat();
  const span = all.length > 0 ? [Math.min(...all), Math.max(...all)] : [0, 1];
  const log = positive(all);
  const goodness = {
    contract: "figure/1",
    width: 460,
    height: 420,
    grid: { rows: 1, columns: 1 },
    plots: [
      {
        id: "goodness",
        row: 0,
        column: 0,
        x: { label: "measured", scale: log ? "log" : "linear" },
        y: { label: "predicted", scale: log ? "log" : "linear" },
        elements: [
          {
            id: "identity",
            kind: "curve",
            label: "identity",
            x: span,
            y: span,
            style: { color: "#444444", line: { type: "dashed", width: 1 }, marker: { type: "none" } },
          },
          ...byObservable.map((series, k) => ({
            id: `${series.id}.goodness`,
            kind: "curve",
            label: series.id,
            x: series.measured,
            y: series.predicted,
            style: {
              color: COLORS[k % COLORS.length],
              line: { type: "none" },
              marker: { type: "circle" },
            },
          })),
        ],
      },
    ],
    title: `Goodness of fit${summary ? ` of ${summary.measurements} measurements` : ""}`,
  };

  return [
    { key: "timecourse", title: "Data and prediction", spec: course },
    { key: "goodness", title: "Goodness of fit", spec: goodness },
  ];
}
