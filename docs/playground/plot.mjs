// Shared scratchpad chart. Keep every input sample and every gap in the SVG.
const NS = "http://www.w3.org/2000/svg";
const colors = ["#116790", "#bd4028", "#147654", "#9d3e72", "#8d5c00", "#48559a"];
const format = value => String(Number(value.toPrecision(5)));

function add(parent, tag, attrs, text) {
  const node = document.createElementNS(NS, tag);
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  if (text !== undefined) node.textContent = text;
  parent.append(node);
  return node;
}

function ticks(low, high, count) {
  const rough = (high - low) / count;
  const power = 10 ** Math.floor(Math.log10(rough));
  const step = power * [1, 2, 5, 10].find(n => n * power >= rough);
  const first = Math.ceil(low / step);
  const result = [];
  for (let i = 0; i <= count && (first + i) * step <= high; i++) {
    result.push((first + i) * step);
  }
  return result;
}

function samples(series, sharedX) {
  const x = series.x ?? sharedX;
  if (!x || x.length !== series.y?.length) throw new Error("Each y value needs an x coordinate.");
  const points = [];
  for (let i = 0; i < x.length; i++) {
    const y = series.y[i];
    if (Number.isFinite(x[i]) && Number.isFinite(y)) points.push({x: x[i], y, i});
  }
  return points;
}

function extent(series, key, margin) {
  let lo = Infinity, hi = -Infinity;
  for (const line of series) {
    for (const point of line.points) {
      lo = Math.min(lo, point[key]);
      hi = Math.max(hi, point[key]);
    }
  }
  const pad = hi === lo ? (Math.abs(lo) || 1) * 0.1 : (hi - lo) * margin;
  return [lo - pad, hi + pad];
}

class TimePlot extends HTMLElement {
  connectedCallback() {
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(this);
  }

  disconnectedCallback() {
    this.resize.disconnect();
  }

  init(spec) {
    this.spec = spec;
    this.lines = spec.series.map((s, i) => ({
      name: s.name ?? `Series ${i + 1}`, color: colors[i % colors.length],
      points: samples(s, spec.x), mode: s.mode ?? "lines", visible: true,
    })).filter(s => s.points.length);
    if (!this.lines.length) throw new Error("No finite points to plot.");
    this.innerHTML = `
      <div class="chart-tools">
        <b></b>
        <button type="button" aria-label="Zoom in">+</button>
        <button type="button" aria-label="Zoom out">−</button>
        <button type="button">Reset</button>
        <button type="button">Save SVG</button>
      </div>
      <svg role="img"></svg>
      <div class="chart-legend"></div>
      <output aria-live="polite"></output>`;
    this.svg = this.querySelector("svg");
    this.querySelector("b").textContent = spec.title ?? "";
    this.querySelector(".chart-legend").setAttribute("aria-label", "Visible series");
    const [plus, minus, reset, save] = this.querySelectorAll("button");
    plus.onclick = () => this.zoom(0.7);
    minus.onclick = () => this.zoom(1 / 0.7);
    reset.onclick = () => this.reset();
    save.onclick = () => this.download();

    for (const line of this.lines) {
      const button = document.createElement("button");
      button.type = "button";
      button.style.setProperty("--series", line.color);
      button.textContent = line.name;
      button.setAttribute("aria-pressed", "true");
      button.onclick = () => {
        if (line.visible && this.visible.length === 1) return;
        line.visible = !line.visible;
        button.setAttribute("aria-pressed", String(line.visible));
        this.reset();
      };
      this.querySelector(".chart-legend").append(button);
    }
    const position = e => (e.clientX - this.svg.getBoundingClientRect().left - this.left) / this.width;
    this.svg.onpointerdown = e => {
      if (e.button !== 0) return;
      this.svg.setPointerCapture(e.pointerId);
      this.drag = {start: position(e), x: this.x};
      this.inspect(position(e));
    };
    this.svg.onlostpointercapture = () => { this.drag = null; };
    this.svg.onpointermove = e => {
      const f = position(e);
      if (this.drag) {
        const {start, x} = this.drag;
        this.setWindow(x[0] + (start - f) * (x[1] - x[0]), x[1] - x[0]);
      }
      this.inspect(f);
    };
    this.svg.onpointerleave = () => this.clearCursor();
    this.svg.ondblclick = reset.onclick;
    this.svg.onwheel = e => {
      if (!e.ctrlKey && !e.metaKey) return;
      e.preventDefault();
      this.zoom(e.deltaY > 0 ? 1.25 : 0.8, Math.max(0, Math.min(1, position(e))));
    };
    this.svg.setAttribute("tabindex", "0");
    this.svg.onkeydown = e => {
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const i = (this.index ?? -1) + (e.key === "ArrowRight" ? 1 : -1);
        this.index = Math.min(this.positions.length - 1, Math.max(0, i));
        const x = this.positions[this.index];
        const span = this.x[1] - this.x[0];
        if (x < this.x[0] || x > this.x[1]) this.setWindow(x - span / 2, span);
        this.inspect((x - this.x[0]) / span);
      } else if (e.key === "Home") this.reset();
      else return;
      e.preventDefault();
    };
    this.reset();
  }

  reset() {
    this.visible = this.lines.filter(s => s.visible);
    this.positions = [...new Set(this.visible.flatMap(s => s.points.map(p => p.x)))].sort((a,b) => a-b);
    this.index = null;
    this.x = this.full = extent(this.visible, "x", 0.025);
    this.y = extent(this.visible, "y", 0.06);
    this.draw();
  }

  setWindow(start, width) {
    const [low, high] = this.full;
    width = Math.min(high - low, Math.max((high - low) / 10000, width));
    start = Math.max(low, Math.min(high - width, start));
    this.x = [start, start + width];
    this.draw();
  }

  zoom(factor, anchor = 0.5) {
    const width = this.x[1] - this.x[0];
    this.setWindow(this.x[0] + width * anchor * (1 - factor), width * factor);
  }

  clearCursor() {
    this.cursor?.replaceChildren();
    this.querySelector("output").textContent = "Hover or use ← → for values. Zoom and drag to pan.";
  }

  inspect(fraction) {
    this.cursor.replaceChildren();
    const x = this.x[0] + fraction * (this.x[1] - this.x[0]);
    const labels = [];
    for (const {name, points, color} of this.visible) {
      let best;
      for (const p of points) {
        if (p.x < this.x[0] || p.x > this.x[1]) continue;
        if (!best || Math.abs(p.x - x) < Math.abs(best.x - x)) best = p;
      }
      if (!best) continue;
      labels.push(`${name}: ${format(best.y)} at ${format(best.x)}`);
      add(this.cursor, "circle", {cx: this.X(best.x), cy: this.Y(best.y), r: 4, fill: color, stroke: "white"});
    }
    this.querySelector("output").textContent = labels.join(" · ") || "No samples in this interval.";
  }

  draw() {
    if (!this.clientWidth) return;
    const {title, xLabel = "", yLabel = ""} = this.spec;
    const W = this.clientWidth, H = Math.round(Math.max(250, Math.min(430, W * 0.53)));
    const svg = this.svg;
    svg.replaceChildren();
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.setAttribute("aria-label", `${title ?? "Plot"}: ${yLabel} by ${xLabel}, ${this.visible.map(s => s.name).join(", ")}`);
    svg.setAttribute("font-family", "sans-serif");
    svg.setAttribute("font-size", "12");
    add(svg, "rect", {width: W, height: H, fill: "#fff"});
    const yt = ticks(...this.y, Math.floor(H / 52));
    const left = this.left = Math.max(50, ...yt.map(y => format(y).length * 7 + 31));
    const width = this.width = Math.max(1, W - left - 26), bottom = H - 46;
    const X = this.X = x => left + width * (x - this.x[0]) / (this.x[1] - this.x[0]);
    const Y = this.Y = y => bottom - (bottom - 18) * (y - this.y[0]) / (this.y[1] - this.y[0]);
    const grid = add(svg, "g", {stroke: "#dee2e5"});
    const text = add(svg, "g", {fill: "#404850", "text-anchor": "middle"});
    for (const y of yt) {
      add(grid, "line", {x1: left, x2: left + width, y1: Y(y), y2: Y(y)});
      add(text, "text", {x: left - 7, y: Y(y) + 4, "text-anchor": "end"}, format(y));
    }
    for (const x of ticks(...this.x, Math.max(2, Math.floor(width / 78)))) {
      add(grid, "line", {x1: X(x), x2: X(x), y1: 18, y2: bottom});
      add(text, "text", {x: X(x), y: bottom + 16}, format(x));
    }
    add(text, "text", {x: left + width / 2, y: H - 7}, xLabel);
    add(text, "text", {transform: `translate(14 ${(bottom + 18) / 2}) rotate(-90)`}, yLabel);
    const graph = add(svg, "svg", {x: left, y: 18, width, height: bottom - 18, overflow: "hidden"});
    for (const {points, mode, color} of this.visible) {
      const path = [];
      for (const [i, p] of points.entries()) {
        const cx = X(p.x) - left, cy = Y(p.y) - 18;
        if (mode !== "markers") {
          const join = i && p.i === points[i - 1].i + 1;
          path.push(`${join ? "L" : "M"}${cx.toFixed(2)},${cy.toFixed(2)}`);
        }
        // Preserve isolated valid samples on either side of missing data.
        const isolated = p.i !== points[i - 1]?.i + 1 && p.i !== points[i + 1]?.i - 1;
        if (mode.includes("markers") || isolated) {
          add(graph, "circle", {cx, cy, r: 3, fill: color});
        }
      }
      if (path.length) add(graph, "path", {d: path.join(""), stroke: color, "stroke-width": 2, fill: "none"});
    }
    this.cursor = add(svg, "g", {"data-cursor": ""});
    this.clearCursor();
  }

  download() {
    const copy = this.svg.cloneNode(true);
    copy.querySelector("[data-cursor]").remove();
    const {title} = this.spec;
    const box = this.svg.viewBox.baseVal;
    copy.querySelector("rect").setAttribute("height", "100%");
    let y = box.height + 16;
    add(copy, "text", {x: 10, y, "font-weight": "bold"}, title ?? "");
    for (const s of this.visible) {
      y += 18;
      add(copy, "text", {x: 10, y, fill: s.color}, s.name);
    }
    copy.setAttribute("viewBox", `0 0 ${box.width} ${y+10}`);
    const url = URL.createObjectURL(new Blob([new XMLSerializer().serializeToString(copy)], {type:"image/svg+xml"}));
    const a = document.createElement("a");
    a.href = url;
    a.download = "plot.svg";
    a.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }
}

customElements.define("time-plot", TimePlot);

export function renderPlot(container, spec) {
  container.replaceChildren();
  if (!spec) return;
  const plot = document.createElement("time-plot");
  plot.init(spec);
  container.append(plot);
  return () => plot.remove();
}
