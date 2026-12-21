// All dependencies load from the same verified site build as the worker.
export async function loadRuntime({base, progress = () => {}}) {
  function url(path) {
    return new URL(path, base).href;
  }
  async function get(path) {
    const response = await fetch(url(path));
    if (!response.ok) throw new Error(`Could not load ${path} (HTTP ${response.status}).`);
    return response;
  }

  progress("Loading Python and the simulation engine…");
  const [{loadPyodide}, {createCompiler}, {createRuntime}, {runScan}, manifest] = await Promise.all([
    import("./pyodide.mjs"), import("./core/compile.mjs"), import("./core/loader.mjs"),
    import("./core/scan.mjs"), get("runtime.json").then(r => r.json()),
  ]);
  const wasm = name => get(`core/runtime/${name}.wasm`).then(r => r.arrayBuffer());
  const [py, compiler, runtime, runner] = await Promise.all([
    loadPyodide({indexURL: base.href}),
    wasm("compiler").then(compiler => createCompiler({compiler})),
    Promise.all([wasm("engine"), wasm("mathlib")]).then(([engine, mathlib]) =>
      createRuntime({engine, mathlib})),
    get("runner.py").then(r => r.text()),
  ]);
  if (py.version !== manifest.pyodideVersion) throw new Error("Runtime changed. Refresh this page.");
  progress("Loading sbmlsim and scientific Python…");
  await py.loadPackage(manifest.wheels.map(url));
  // Retain just the last compiled model. A parameter edit reuses its code,
  // while every run has fresh integrator state and a new scan plan.
  let previous, compiled;
  py.registerJsModule("_sbmlsim_wasm", {
    async run_petab(request) {
      const {openPetab} = await import("./core/petab.mjs");
      const {files, yaml, x, maxIterations} = JSON.parse(request);
      const problem = await openPetab({compiler, runtime, files, yaml});
      try {
        const {parameters} = problem;
        if (maxIterations !== null) {
          const {x, objective, iterations, status} = await problem.fit({maxIterations});
          return {parameters, x, objective, iterations, status};
        }
        const {llh, chi2, simulated, sigma, simulationTable, failures} =
          await problem.evaluate(x ?? undefined);
        return {
          parameters, llh, chi2, simulated, sigma, simulation_table: simulationTable,
          failures: failures.map(({simulation, message}) => [simulation, message]),
        };
      } finally {
        problem.close();
      }
    },
    async run_scan(xml, request) {
      if (previous !== xml) {
        compiled = compiler.compile(xml, {parameterJacobian: false});
        previous = xml;
      }
      const answer = await runScan(JSON.parse(request), {compiler, runtime, model: compiled});
      // JS null becomes JsNull in Pyodide. An absent optional field gives
      // scan_result the same None it gets from the native bindings.
      for (const key of ["errors", "block"]) {
        if (answer[key] === null) delete answer[key];
      }
      return answer;
    },
  });
  py.runPython(runner);
  const run = py.globals.get("run_cell");
  return async (source, xml) => JSON.parse(await run(source, xml ?? ""));
}
