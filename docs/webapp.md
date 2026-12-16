# Web app

Every model has a web app: one HTML file which shows the interactive panels of the model ([Interactive panels](serve.md)) and simulates them in the browser of its reader. The model is compiled to WebAssembly by [sbmlsim-core](https://matthiaskoenig.github.io/sbmlsim-core/), the panels are drawn by the components of [sbmlsim-web](https://matthiaskoenig.github.io/sbmlsim-web/), and the file embeds everything it runs: the panels and the app of the model, the compiled models, the engine and the JavaScript. It needs no server and no network and opens from disk (`file://`), from a repository or from GitHub Pages.

## With the factory of a project

`Project.create_models` writes the web assets of the model after its factory, into the directory the factory wrote the models into, from the SBML it just wrote, so they are always the ones of the models next to them:

- `wasm/<stem>/model.wasm` and `model.json`, every variant of the model compiled by sbmlsim-core (the layout of `sbmlsim-core compile`, which the JavaScript host of sbmlsim-core loads);
- `<name>_app.html`, the app of the model.

A rebuild (`create_models(out)`, the kind `factory` of the run layer) writes them into the rebuild, and the same models give the same files, so the comparison of a rebuild with the package holds them as well. The app of a rebuild is written of a copy of the project of the package with the root, the directory of the factory and the variants of the rebuild (`Project.relocated`; a declaration of a callable is called with that project, see [Project](project.md)): the data under the panels and the adopted fits with their records stay the ones of the package, so the panels of the app of a rebuild carry the fitted noise of the error models of the adopted fits (`Project.fitted_noise`) as the app of the build in place does. The copy keeps the class of the project, so a framework which subclasses `Project` keeps its fields and the methods it overrides in a rebuild, e.g. pkpdsim, whose model names its adopted fits in a field of its own (`adopted_ids`), and it is not validated again, so a path the subclass binds to its root, e.g. the archive of its release, stays the one of the package. A project switches them off with `web_app=False`. A model which declares no panel and no app gets the panels and the app of `Project.default_app`: by default the panels of `Project.default_panels`, the time courses of its species (`sbmlsim.webapp.assets.default_panel`), of the variables of its rules for a model without species, and no app; a framework which knows more of its models overrides it, e.g. pkpdsim with an app of pages of the doses and dosing protocols, the diseases and the scans of a pharmacokinetic model, each of small panels (`AppPage.size`) of the readouts its experiments compare with data, and the variants of the model a reader switches between. The panels of `default_app` are the ones of the default variant; a variant which shows them otherwise, e.g. the classes of a renal impairment at the healthy GFR of the build of the other sex, gets its own declaration of them from `Project.default_variant_panels(panels, variants)`, which a framework overrides as well (none by default). The app of an override names the licenses of the release of the project, `App(licenses=self.default_app_licenses())` (`ReleaseSettings.app_licenses`, e.g. `Models: CC BY-SA 4.0` and `Data: CC BY 4.0`, none without a release): the factory refuses an app, declared or of `default_app`, which does not name the data license of the release (`ReleaseSettings.data_license`, `sbmlsim.release.settings.app_license_problem`), with a `ValueError` naming the missing entry.

The release of a model (`sbmlsim.release`) copies the app and the compiled variants into `models/` of the release repository and adds the page **App** to its documentation, the app in a frame and a link to the file, and a link to the README.

## Of an SBML file

```bash
python -m sbmlsim.webapp model.xml -o out    # writes out/model_app.html
```

The app shows the panels the model declares in its annotation (`sbmlsim.panel_sbml`), else the time courses of its species.

```py
from pathlib import Path

from sbmlsim.webapp.assets import app_project
from sbmlsim.webapp.page import write_app

write_app(app_project(Path("model.xml")), Path("out"))
```

## A link to a page of the app

The query of the address opens the app on one of its pages: `<name>_app.html?page=<id>`, where `<id>` is the `id` of an `AppPage` of the app (`sbmlsim.panel.AppPage`), e.g. `apixaban_app.html?page=body`, and `?page=information` opens its information view. Without the query, and for an id the app has no page of, it opens on its first page. A switch of the page writes the page into the address in place, so a reload and a copied link open the page the reader is on, while the back button leaves the app and does not step through its pages; the rest of the query and the fragment stay as they are. It works from disk (`file:///.../apixaban_app.html?page=body`) as well as from a server.

The address of an app in an iframe is the address of its frame, so a page or a slide deck which embeds one app twice opens each frame on its own page, and a switch in one of them changes neither the other frame nor the address of the page around them:

```html
<iframe src="apixaban_app.html" title="Apixaban"></iframe>
<iframe src="apixaban_app.html?page=body" title="Apixaban, the whole-body model"></iframe>
```

This is the attribute `address` of `<sbmlsim-app>`, which the page sets (sbmlsim-web 0.16.0, [The page in the address](https://matthiaskoenig.github.io/sbmlsim-web/components/#the-page-in-the-address)).

## How the page works

The page is the bundle of the service, `panelbundle/8` ([Interactive panels](serve.md#the-static-bundle)), without the time of its export, with every model of the bundle compiled, one per variant (`sbmlsim.webapp.compile`: a hierarchical model flattened, the uncertainties of `distrib` stripped, a model of every level as it is; a draw of `distrib` in an initial assignment compiled, which the page draws from the seed of its run as the service draws it (of its panel, or of the point of the experiment of a live figure), and a math elsewhere which draws from a distribution of `distrib` refused). The inline build of the JavaScript host of sbmlsim-core (`sbmlsim_core.web.script()`) answers the routes of the service inside the page from the embedded bundle, with the simulations on a pool of Web Workers started from the embedded worker, and the app of sbmlsim-web talks to it as the endpoint `local:<name>`. The runtime is the one of the installed sbmlsim-core (`sbmlsim_core.runtime_wasm()`), so the compiled models and the engine are of one release. An app with map panels, live figures or population panels also embeds the renderer of the figures of sbmlsim-core (`sbmlsim_core.plot_wasm()`, about 1.8 MB), which it registers for sbmlsim-web (`registerRenderer`) to draw them with, together with the summaries of a sample of sbmlsim-core (`boxStats`, `histogram`), the box and the histogram of `sbmlsim.sensitivity.plots` by their bits, which a population is drawn with; an app of panels alone embeds none of it and is the page it was; the page names the versions of sbmlsim, sbmlsim-core and sbmlsim-web and carries the notices of the libraries of the engine, the licenses of the components and the third-party notices of sbmlsim-web (the sources and licenses of the icons of the knobs), as the plain text of a NOTICE file (`sbmlsim.webapp.notices.plain_notices`, since a page which loads nothing from the network renders no markdown): an app shows them in its information view, which takes them in its slot `licenses`, and a page of panels alone in its footer. An app ends in the footer of the lab which sbmlsim-web draws (since 0.15.0: the disclaimer "A research tool, provided as is.", the versions and the copyright); the page slots into the app, above it, the note of the versions which simulated it and the rest of the disclaimer, that it is not fit for any clinical application, and names sbmlsim-core in its line (the slot `footer-libraries`). A page of panels alone has no such footer and says the whole disclaimer in its own.

A page of the figure of an app is an explorer ([Explorer pages](serve.md#explorer-pages)): the drawing and the card of its knobs, the scan button of every knob the page scans, the small multiples of the maps of a scan and a drawing which follows the knobs, which the page draws as the service does, from the app embedded in it. A page shows the map panels and the live figures of the model with the panels ([Map panels](serve.md#map-panels), [Live figures](serve.md#live-figures)), and simulates them in the browser as it simulates a panel: the bundle carries the recipe of the run of a map and of every simulation of a live figure. It shows the population panels of the model as well ([Population panels](serve.md#population-panels)), whose patients it simulates in the browser on the population SBML of each, compiled into a directory of its own, with the scores of the service. A page of a project without an app shows a `<sbmlsim-panel>` per panel and a `<sbmlsim-population>` per population panel of the default variant. A live figure is derived from a run of its experiment, so `write_assets` runs the experiment of every live figure the model declares when it writes the app, with the simulator of the project, for the spec of its figure; the bound elements of that spec carry no data, which the page fills from its own runs, so the app carries no precomputed curve and does not depend on what the simulations compute.

The components of sbmlsim-web are vendored into `sbmlsim/resources/web/sbmlsim-web` at a pinned version, checked against the integrity of the registry of npm (`scripts/web_assets.py`).
