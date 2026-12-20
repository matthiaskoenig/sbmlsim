const docs = "https://matthiaskoenig.github.io/";
const github = "https://github.com/matthiaskoenig/";


function link(label, href) {
  const anchor = document.createElement("a");
  anchor.href = href;
  anchor.textContent = label;
  anchor.target = "_blank";
  anchor.rel = "noopener";
  return anchor;
}

function library(label, href, version, releases) {
  const part = document.createElement("span");
  part.append(link(label, href));
  if (version) part.append(" ", link(version, releases + encodeURIComponent(version)));
  return part;
}

// Keep the lab's disclaimer and links even if the browser runtime fails to load.
export function labFooter(name = document.querySelector("python-scratchpad").getAttribute("package")) {
  const repository = github + name;
  const coreName = name + "-core";
  const footer = document.createElement("footer");
  footer.className = "sp-lab";
  footer.innerHTML = `
    <p>A research tool, provided as is.</p>
    <p class="sp-lab-line">
      <span>built with <span data-libraries></span> · <span data-repository></span></span>
      <span>© ${name === "sbmlsim" ? 2019 : 2018}-2026 Matthias König · <span data-lab></span></span>
    </p>`;
  footer.querySelector("[data-repository]").append(link("GitHub", repository), " (MIT)");
  footer.querySelector("[data-lab]").append(link("livermetabolism.com", "https://livermetabolism.com"));

  const built = footer.querySelector("[data-libraries]");
  built.append(link(name, docs + name + "/"));
  fetch(new URL("runtime.json", import.meta.url)).then(response => response.json())
    .then(({version, commit, core, pyodideVersion, pyodide}) => {
      const app = library(name, docs + name + "/", version, repository + "/releases/tag/");
      if (commit) app.append(" (", link(commit.slice(0, 7), repository + "/commit/" + encodeURIComponent(commit)), ")");
      built.replaceChildren(
        app, ", ",
        library(coreName, name === "pkpdutils" ? github + coreName : docs + coreName + "/", core, github + coreName + "/releases/tag/v"), ", ",
        library("Pyodide", "https://pyodide.org/", pyodideVersion ?? pyodide, "https://github.com/pyodide/pyodide/releases/tag/"),
      );
    }).catch(() => {
      // The scratchpad reports a missing runtime in its status area.
    });
  return footer;
}
