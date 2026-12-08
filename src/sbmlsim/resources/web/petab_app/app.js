// The PEtab app of the documentation: it fits a PEtab v2 problem in the reader's browser.
//
// The page owns the controls, the progress and the figures; the fit runs in `fit-worker.js`,
// whose own pool of workers runs the simulations, so nothing of a fit happens on this thread.
// The engine, its runtime and the renderer are fetched when a reader starts a fit and not when
// the page loads, so reading the page costs a few kilobytes.

(function () {
  "use strict";

  const MOUNT = "sbmlsim-petab-app";
  const BASE = (document.currentScript && document.currentScript.src
    ? document.currentScript.src
    : "petab_app/app.js"
  ).replace(/app\.js(\?.*)?$/, "");

  const READ_AS_TEXT = /\.(tsv|csv|ya?ml|xml|sbml|txt)$/i;
  const REFERENCE = {
    optimum: "the published optimum",
    nominal: "the log-likelihood at the nominal parameters",
    none: null,
  };

  /** An element with attributes and children, the one way this app builds its DOM. */
  function h(tag, attributes, ...children) {
    const node = document.createElement(tag);
    for (const [name, value] of Object.entries(attributes || {})) {
      if (value === undefined || value === null || value === false) continue;
      if (name === "class") node.className = value;
      else if (name === "text") node.textContent = value;
      else if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
      else node.setAttribute(name, value === true ? "" : String(value));
    }
    for (const child of children.flat()) {
      if (child === undefined || child === null || child === false) continue;
      node.append(child instanceof Node ? child : document.createTextNode(String(child)));
    }
    return node;
  }

  /** A number for a reader: four significant digits, and the exponent where it is large. */
  function show(value, digits) {
    if (value === null || value === undefined) return "-";
    const number = Number(value);
    if (!Number.isFinite(number)) return Number.isNaN(number) ? "NaN" : number > 0 ? "inf" : "-inf";
    const magnitude = Math.abs(number);
    if (number === 0) return "0";
    if (magnitude >= 1e5 || magnitude < 1e-4) return number.toExponential((digits || 4) - 1);
    return number.toPrecision(digits || 4).replace(/\.?0+$/, "");
  }

  function App(root) {
    const ui = {};
    let worker = null;
    let problem = null;
    let chosen = null;
    let running = false;
    let plot = null;
    let core = null;

    /** Writes a line into the log, the newest at the bottom. */
    function log(text, failed) {
      const line = h("div", { class: failed ? "petab-fail" : null }, text);
      ui.log.append(line);
      ui.log.scrollTop = ui.log.scrollHeight;
    }

    /** Sets the bar and the text beside it. */
    function stage(text, fraction) {
      ui.stage.textContent = text || "";
      ui.fill.style.width = `${Math.max(0, Math.min(1, fraction || 0)) * 100}%`;
    }

    /** The files of the chosen example, or of the upload. */
    async function chosenFiles() {
      const upload = ui.upload.files;
      if (upload && upload.length > 0) {
        const files = {};
        for (const file of upload) {
          if (!READ_AS_TEXT.test(file.name)) continue;
          files[file.name.split("/").pop()] = await file.text();
        }
        if (Object.keys(files).length === 0) {
          throw new Error("the upload has no table, model or YAML file of a PEtab problem");
        }
        // the count is the files which were read, not the files which were chosen: a reader
        // who selects a whole directory hands over its README and its notes as well
        const read = Object.keys(files).length;
        return {
          files,
          title: `${read} uploaded ${read === 1 ? "file" : "files"}`,
          reference: null,
          kind: "none",
        };
      }
      const entry = ui.examples.value;
      const answer = await fetch(`${BASE}examples/${entry}.json`);
      if (!answer.ok) throw new Error(`the example ${entry} did not load (${answer.status})`);
      const content = await answer.json();
      return {
        files: content.files,
        title: content.title,
        reference: content.reference,
        kind: content.reference_kind,
      };
    }

    /** The one worker of the app, made when the first fit starts. */
    function workerOf() {
      if (worker) return worker;
      worker = new Worker(`${BASE}fit-worker.js`);
      worker.onmessage = (message) => answer(message.data);
      worker.onerror = (event) => {
        log(`the worker stopped: ${event.message || "no message"}`, true);
        stage("");
        finished();
      };
      return worker;
    }

    /** Draws a figure of the fit with the renderer of sbmlsim-core. */
    async function draw(figure) {
      if (!core) {
        await new Promise((resolve, reject) => {
          const script = h("script", { src: `${BASE}host.js` });
          script.onload = resolve;
          script.onerror = () => reject(new Error("the host did not load"));
          document.head.append(script);
        });
        core = window.sbmlsimCore;
      }
      if (!plot) plot = await core.loadPlot(`${BASE}plot.wasm`);
      const container = h("figure", { "data-figure": figure.key });
      ui.figures.append(container);
      core.attachFigure(container, plot, figure.spec);
    }

    /** What the worker says. */
    async function answer(message) {
      if (message.kind === "stage") {
        stage(message.text, 0.04);
        log(message.text);
      } else if (message.kind === "opened") {
        problem = message.summary;
        log(
          `the problem has ${message.summary.parameters.length} estimated parameters, ` +
            `${message.summary.measurements} measurements and ` +
            `${message.summary.simulations} simulations; it runs on ${message.workers} ` +
            `${message.workers === 1 ? "worker" : "workers"}`,
        );
        if (message.fallback) log(message.fallback, true);
        showProblem(message.summary);
        workerOf().postMessage({
          kind: "fit",
          starts: Number(ui.starts.value),
          seed: Number(ui.seed.value),
          files: chosen.files,
        });
      } else if (message.kind === "progress") {
        progress(message.event);
      } else if (message.kind === "done") {
        await result(message.result);
        finished();
      } else if (message.kind === "failed") {
        log(message.message, true);
        stage("");
        finished();
      }
    }

    /** A step or a finished start. */
    function progress(event) {
      const of = event.of || Number(ui.starts.value);
      if (event.kind === "step") {
        stage(
          `start ${event.start + 1} of ${of}, step ${event.step}` +
            (event.simulations ? ` (${event.simulations} simulations)` : ""),
          (event.start + 0.5) / of,
        );
      } else if (event.kind === "run") {
        const run = event.run;
        log(
          `start ${event.start + 1} of ${of}: objective ${show(run.objective)}` +
            ` after ${run.evaluations} evaluations of ${run.iterations} steps, ${run.status}` +
            (run.converged ? "" : " (did not converge)"),
        );
        stage(`${event.start + 1} of ${of} starts`, (event.start + 1) / of);
      }
    }

    /** The table of the problem, shown as soon as it is open. */
    function showProblem(summary) {
      ui.results.replaceChildren(
        h(
          "section",
          {},
          h("h3", { text: "The problem" }),
          h(
            "table",
            {},
            h(
              "thead",
              {},
              h(
                "tr",
                {},
                ["parameter", "nominal", "lower", "upper"].map((name) => h("th", { text: name })),
              ),
            ),
            h(
              "tbody",
              {},
              summary.parameters.map((parameter) =>
                h(
                  "tr",
                  {},
                  h("td", { text: parameter.id }),
                  h("td", { text: show(parameter.nominal) }),
                  h("td", { text: show(parameter.lower) }),
                  h("td", { text: show(parameter.upper) }),
                ),
              ),
            ),
          ),
        ),
      );
    }

    /** The result of the fit: its metrics, its parameters, its starts and its figures. */
    async function result(done) {
      if (!done.best) {
        log("the fit ran no start", true);
        return;
      }
      const llh = -done.best.objective;
      const converged = done.runs.filter((run) => run.converged).length;
      const reference = ui.reference;
      ui.results.replaceChildren(
        h(
          "section",
          {},
          h("h3", { text: "The fit" }),
          h(
            "div",
            { class: "petab-metrics" },
            metric("log-likelihood", show(llh, 6)),
            metric("chi squared", show(done.evaluation ? done.evaluation.chi2 : null, 6)),
            metric("starts converged", `${converged} of ${done.runs.length}`),
            metric("seconds", show(done.seconds, 3)),
            reference ? metric("reference", show(reference, 6)) : null,
          ),
        ),
        h(
          "section",
          {},
          h("h3", { text: "The fitted parameters" }),
          h(
            "table",
            {},
            h(
              "thead",
              {},
              h(
                "tr",
                {},
                ["parameter", "fitted", "nominal", "lower", "upper"].map((name) =>
                  h("th", { text: name }),
                ),
              ),
            ),
            h(
              "tbody",
              {},
              (problem ? problem.parameters : []).map((parameter, k) =>
                h(
                  "tr",
                  {},
                  h("td", { text: parameter.id }),
                  h("td", {}, h("strong", { text: show(done.best.x[k], 6) })),
                  h("td", { text: show(parameter.nominal) }),
                  h("td", { text: show(parameter.lower) }),
                  h("td", { text: show(parameter.upper) }),
                ),
              ),
            ),
          ),
        ),
        h(
          "section",
          {},
          h("h3", { text: "The starts" }),
          h(
            "table",
            {},
            h(
              "thead",
              {},
              h(
                "tr",
                {},
                ["start", "objective", "steps", "evaluations", "simulations", "status"].map(
                  (name) => h("th", { text: name }),
                ),
              ),
            ),
            h(
              "tbody",
              {},
              done.runs.map((run) =>
                h(
                  "tr",
                  { class: run.converged ? "petab-converged" : "petab-unconverged" },
                  h("td", { text: String(run.index + 1) }),
                  h("td", { text: show(run.objective, 6) }),
                  h("td", { text: String(run.iterations) }),
                  h("td", { text: String(run.evaluations) }),
                  h("td", { text: String(run.simulations) }),
                  h("td", { text: run.status }),
                ),
              ),
            ),
          ),
        ),
        h("section", {}, h("h3", { text: "The data and the fit" }), (ui.figures = h("div", { class: "petab-figures" }))),
      );
      log(
        `the best of ${done.runs.length} starts has a log-likelihood of ${show(llh, 6)}` +
          (done.stopped ? " (the fit was stopped)" : ""),
      );
      if (reference !== null && reference !== undefined) {
        // the difference is reported only against a reference which is exact here (the
        // log-likelihood at the nominal parameters, which this app computes itself); a
        // published optimum is quoted at the precision it was published with, and a
        // difference against it would read as though those digits were the problem's
        const exact = ui.referenceKind === "nominal";
        const gap = llh - reference;
        log(
          `the reference is ${show(reference, 6)}` +
            (exact
              ? `, this fit is ${show(Math.abs(gap), 3)} ${gap >= 0 ? "above" : "below"} it`
              : ""),
        );
      }
      stage(`done in ${show(done.seconds, 3)} s`, 1);
      for (const figure of done.figures || []) {
        try {
          await draw(figure);
        } catch (error) {
          log(`the figure ${figure.key} was not drawn: ${error.message}`, true);
        }
      }
    }

    function metric(name, value) {
      return h("div", {}, h("span", { text: name }), h("strong", { text: value }));
    }

    /** Starts a fit. */
    async function start() {
      if (running) return;
      running = true;
      ui.run.disabled = true;
      ui.cancel.disabled = false;
      ui.log.replaceChildren();
      ui.results.replaceChildren();
      ui.figures = h("div", { class: "petab-figures" });
      try {
        chosen = await chosenFiles();
        ui.reference = chosen.reference;
        ui.referenceKind = chosen.kind;
        const note = REFERENCE[chosen.kind];
        log(`${chosen.title}${note ? `, compared with ${note}` : ""}`);
        workerOf().postMessage({
          kind: "open",
          files: chosen.files,
          workers: Number(ui.workers.value) || undefined,
        });
      } catch (error) {
        log(error.message, true);
        finished();
      }
    }

    function finished() {
      running = false;
      ui.run.disabled = false;
      ui.cancel.disabled = true;
    }

    function cancel() {
      if (!running) return;
      log("stopping at the next step");
      workerOf().postMessage({ kind: "cancel" });
    }

    /** Says which problem the next fit runs on, under the controls. */
    function describe() {
      const chosenFiles = ui.upload.files;
      if (chosenFiles && chosenFiles.length > 0) {
        const many = chosenFiles.length === 1 ? "file" : "files";
        ui.note.textContent =
          `the fit runs on the ${chosenFiles.length} uploaded ${many}; ` +
          "choosing a problem above drops them";
        return;
      }
      const entry = (ui.index || []).find((one) => one.id === ui.examples.value);
      ui.note.textContent = entry ? entry.note : "";
    }

    /** Builds the controls and fills the examples. */
    async function build() {
      const cores = navigator.hardwareConcurrency || 4;
      ui.examples = h("select", { id: "petab-problem" });
      ui.upload = h("input", {
        id: "petab-upload",
        type: "file",
        multiple: true,
        accept: ".yaml,.yml,.tsv,.xml,.sbml",
        onchange: () => describe(),
      });
      ui.starts = h("input", { id: "petab-starts", type: "number", min: "1", max: "200", step: "1", value: "10" });
      ui.seed = h("input", { id: "petab-seed", type: "number", min: "0", max: "999999", step: "1", value: "0" });
      ui.workers = h("input", {
        id: "petab-workers",
        type: "number",
        min: "1",
        max: "32",
        step: "1",
        value: String(Math.max(1, Math.min(8, cores - 1))),
      });
      ui.run = h("button", { type: "button", onclick: start }, "Fit");
      ui.cancel = h("button", { type: "button", class: "petab-quiet", disabled: true, onclick: cancel }, "Cancel");
      ui.fill = h("div", {});
      ui.stage = h("span", { class: "petab-stage" });
      ui.log = h("div", { class: "petab-log" });
      ui.results = h("div", { class: "petab-results" });
      ui.figures = h("div", { class: "petab-figures" });
      ui.note = h("p", { class: "petab-note" });

      root.className = "petab-app";
      root.replaceChildren(
        h(
          "div",
          { class: "petab-controls" },
          h("label", { class: "petab-field petab-field-problem" }, h("span", { text: "problem" }), ui.examples),
          h("label", { class: "petab-field" }, h("span", { text: "starts" }), ui.starts),
          h("label", { class: "petab-field" }, h("span", { text: "seed" }), ui.seed),
          h("label", { class: "petab-field" }, h("span", { text: "workers" }), ui.workers),
          h("div", { class: "petab-field petab-field-button" }, h("span", { text: " " }), ui.run),
          h("div", { class: "petab-field petab-field-button" }, h("span", { text: " " }), ui.cancel),
          h("label", { class: "petab-field petab-field-upload" }, h("span", { text: "or upload a PEtab v2 problem (its YAML, tables and model)" }), ui.upload),
          ui.note,
        ),
        h("div", { class: "petab-status" }, h("div", { class: "petab-bar" }, ui.fill), ui.stage),
        ui.log,
        ui.results,
      );

      try {
        const answer = await fetch(`${BASE}examples/index.json`);
        if (!answer.ok) throw new Error(`the examples did not load (${answer.status})`);
        const index = await answer.json();
        ui.index = index;
        for (const entry of index) {
          ui.examples.append(h("option", { value: entry.id, text: `${entry.title} (${entry.citation})` }));
        }
        ui.examples.addEventListener("change", () => {
          // choosing a problem drops an upload, which is the only way back to the examples:
          // a file input cannot be cleared by a reader, and disabling the dropdown instead
          // would leave a reader who uploaded once with no way back short of reloading
          ui.upload.value = "";
          describe();
        });
        describe();
      } catch (error) {
        ui.note.textContent = `${error.message}. Run \`uv run python scripts/petab_app.py\` to write the assets of the app.`;
        ui.run.disabled = true;
      }
    }

    build();
  }

  const root = document.getElementById(MOUNT);
  if (root) App(root);
})();
