import {Execution} from "./execution.mjs";
import {labFooter} from "./footer.mjs";
import {renderPlot} from "./plot.mjs";

async function resource(name) {
  const response = await fetch(new URL(name, import.meta.url));
  if (!response.ok) throw new Error(`Could not load ${name} (HTTP ${response.status}).`);
  return response.text();
}

function tableView({title, columns, rows}) {
  const table = document.createElement("table");
  if (title) table.createCaption().textContent = title;
  const header = table.createTHead().insertRow();
  for (const column of columns) {
    const th = document.createElement("th");
    th.scope = "col";
    th.textContent = column;
    header.append(th);
  }
  const body = table.createTBody();
  for (const values of rows) {
    const row = body.insertRow();
    for (const value of values) row.insertCell().textContent = value ?? "";
  }
  return table;
}

class PythonScratchpad extends HTMLElement {
  disconnectedCallback() {
    this.events.abort();
    this.execution?.stop();
    this.editor?.destroy();
    this.classList.remove("sp-expanded");
  }

  async connectedCallback() {
    const pkg = this.getAttribute("package");
    this.events = new AbortController();
    const {signal} = this.events;
    this.innerHTML = `
      <div class="sp-tools">
        <select aria-label="Example" disabled></select>
        <input type="file" accept=".xml,.sbml,application/xml,text/xml" hidden>
        <button data-upload disabled hidden>Open SBML</button>
        <button data-reset disabled>Reset</button>
        <button data-screen aria-pressed="false">
          <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden="true">
            <path d="M1 6V1h5m4 0h5v5m0 4v5h-5m-4 0H1v-5" fill="none" stroke="currentColor" stroke-width="1.6"/>
          </svg><span>Full screen</span>
        </button>
      </div>
      <div class="sp-workspace">
        <div class="sp-source">
          <div class="sp-tools">
            <strong>Python</strong>
            <label><input data-live type="checkbox" checked disabled> Live</label>
            <button data-run title="Ctrl / ⌘ + Enter" disabled>▶ Run</button>
          </div>
          <div class="sp-editor"></div>
        </div>
        <section aria-label="Results">
          <div class="sp-tools">
            <button data-tab="plot" aria-pressed="true">Plot</button>
            <button data-tab="table" hidden>Table</button>
            <button data-tab="sbml" hidden>SBML</button>
            <button data-tab="messages">Console</button>
          </div>
          <div class="sp-results">
            <pre class="sp-error" role="alert" hidden></pre>
            <div data-panel="plot"></div>
            <div data-panel="table" hidden></div>
            <pre data-panel="sbml" tabindex="0" hidden></pre>
            <pre data-panel="messages" tabindex="0" hidden></pre>
          </div>
        </section>
      </div>
      <div class="sp-status">
        <span role="status">Loading editor…</span><kbd>Ctrl / ⌘ + Enter</kbd>
      </div>`;
    this.append(labFooter(pkg));
    const el = selector => this.querySelector(selector);
    const select = el("select"), live = el("[data-live]"), file = el("[type=file]");
    const run = el("[data-run]"), screen = el("[data-screen]"), upload = el("[data-upload]");
    const status = el("[role=status]"), error = el("[role=alert]"), results = el(".sp-results");
    const drafts = new Map();
    const panels = Object.fromEntries([...this.querySelectorAll("[data-panel]")].map(panel => [panel.dataset.panel, panel]));
    let examples, tools, uploaded, tab = "plot", output;
    const show = name => {
      tab = name;
      for (const button of this.querySelectorAll("[data-tab]")) {
        button.setAttribute("aria-pressed", String(button.dataset.tab === tab));
      }
      for (const [key, panel] of Object.entries(panels)) panel.hidden = key !== tab || !error.hidden;
      if (!error.hidden || !output || panels[tab].childNodes.length) return;
      if (tab === "plot") {
        for (const plot of output.plots) {
          const container = document.createElement("div");
          panels.plot.append(container);
          try {
            renderPlot(container, plot);
          } catch (e) {
            container.textContent = e.message;
            container.classList.add("sp-error");
          }
        }
      } else if (tab === "table") {
        panels.table.replaceChildren(...output.tables.map(tableView));
      } else if (tab === "sbml") tools.showXML(panels.sbml, output.sbml);
    };
    const message = (text, outcome = "") => {
      status.dataset.outcome = outcome;
      status.textContent = text;
    };
    const clear = () => {
      output = null;
      error.hidden = true;
      for (const panel of Object.values(panels)) panel.replaceChildren();
    };
    const update = data => {
      run.textContent = data.status ? "■ Stop" : "▶ Run";
      run.toggleAttribute("data-running", Boolean(data.status));
      if (data.superseded) return;
      if (data.status) return message(data.status, "running");
      results.removeAttribute("aria-busy");
      clear();
      if (data.error) {
        if (tools) tools.showTraceback(error, data.error);
        else error.textContent = data.error;
        error.hidden = false;
        show(tab);
        message("Execution failed", "issues");
        return;
      }
      output = data.result;
      const available = {
        plot: output.plots?.length, table: output.tables?.length,
        sbml: output.sbml, messages: true,
      };
      for (const button of this.querySelectorAll("[data-tab]")) {
        button.hidden = !available[button.dataset.tab];
      }
      panels.messages.textContent = output.messages || "No console output.";
      this.editor.complete({"": output.completions || []});
      show(available[tab] ? tab : Object.keys(available).find(key => available[key]));
      message("Run complete", "ok");
    };

    const execution = this.execution = new Execution(() => ({
      source: this.editor.text(),
      xml: select.value === "upload" ? uploaded : null,
    }), update);
    const change = (immediate = false) => {
      if (live.checked || immediate) {
        results.setAttribute("aria-busy", "true");
        message("Updating…", "running");
        execution.schedule(immediate ? 0 : 450);
      } else {
        execution.invalidate();
        results.removeAttribute("aria-busy");
        message("Live paused · Run to update");
      }
    };
    const load = () => {
      const key = select.value;
      this.editor.load(drafts.get(key) ?? examples[key]);
      clear();
      show("plot");
      change(key === "upload");
    };
    run.onclick = () => {
      if (execution.active === null) return change(true);
      execution.stop();
      results.removeAttribute("aria-busy");
      update({superseded: true});
      message("Stopped · Run to restart");
    };
    live.onchange = () => change();
    select.onchange = load;
    el("[data-reset]").onclick = () => {
      drafts.delete(select.value);
      load();
    };
    upload.onclick = () => file.click();
    file.onchange = async () => {
      const selected = file.files[0];
      if (!selected) return;
      file.value = "";
      try {
        if (selected.size > 5 * 1024 ** 2) throw new Error("Choose an SBML file up to 5 MiB.");
        const xml = new TextDecoder("utf-8", {fatal: true}).decode(await selected.arrayBuffer());
        examples.upload ??= await resource("upload.py");
        uploaded = xml;
        el('option[value="upload"]')?.remove();
        select.add(new Option(selected.name, "upload", true, true));
        drafts.delete("upload");
        load();
      } catch (e) {
        execution.stop();
        update({error: e.message});
      }
    };
    for (const button of this.querySelectorAll("[data-tab]")) {
      button.onclick = () => show(button.dataset.tab);
    }

    const layout = () => {
      const expanded = document.fullscreenElement === this || this.classList.contains("sp-expanded");
      screen.setAttribute("aria-pressed", String(expanded));
      el("[data-screen] span").textContent = expanded ? "Exit full screen" : "Full screen";
    };
    document.addEventListener("fullscreenchange", layout, {signal});
    document.addEventListener("keydown", event => {
      if (event.key === "Escape" && this.classList.contains("sp-expanded")) {
        this.classList.remove("sp-expanded");
        layout();
      }
    }, {signal});
    screen.onclick = async () => {
      if (document.fullscreenElement === this) return document.exitFullscreen();
      if (!this.classList.contains("sp-expanded") && document.fullscreenEnabled) {
        try {
          await this.requestFullscreen();
          return;
        } catch {
          // Some embedded browsers deny native fullscreen. Fill the page instead.
        }
      }
      this.classList.toggle("sp-expanded");
      layout();
    };

    try {
      const [source, editorTools] = await Promise.all([
        resource("examples.json"), import("./editor.mjs"),
      ]);
      if (signal.aborted) return;
      tools = editorTools;
      examples = JSON.parse(source);
      for (const label of Object.keys(examples)) select.add(new Option(label, label));
      this.editor = tools.pythonEditor(el(".sp-editor"), code => {
        drafts.set(select.value, code);
        change();
      }, () => change(true));
      for (const control of [run, select, live, el("[data-upload]"), el("[data-reset]")]) {
        control.disabled = false;
      }
      upload.hidden = pkg !== "sbmlsim";
      load();
    } catch (e) {
      update({error: e.message});
    }
  }
}

customElements.define("python-scratchpad", PythonScratchpad);
