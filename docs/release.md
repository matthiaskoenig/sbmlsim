# Release of a model repository

Every model of a package can be published as a repository of its own (`hctz-model`, `glimepiride-model`, ...), archived by Zenodo and cited by its DOI. `sbmlsim.release` makes the complete release of such a repository from the [project](project.md) of the model package, the same way for every model: the build is the kind `release` of the [run layer](run.md) and the publishing the local step `python -m sbmlsim.release publish`.

The release repository holds only what the build generates. The models, the simulations and the fit reports are created in the release repository from the exported package and its released dependencies, so a release proves that the model runs on its own. Nothing in a release repository is edited by hand: a change is made in the model package and released again. Once a model has its release metadata and the one-time setup is done, a release needs no manual step before, during or after the commands.

## The release metadata of a project

What the package does not know about a release is `Project.release`, the `ReleaseSettings` of `sbmlsim.release.settings` (standard library only, a project which is not released has `None`):

```python
from sbmlsim.release.settings import Author, ReleaseSettings

release = ReleaseSettings(
    title="Model of hydrochlorothiazide",
    repository="matthiaskoenig/hctz-model",
    doi="10.5281/zenodo.15427418",
    authors=[
        Author(
            "König, Matthias",
            orcid="0000-0003-1725-179X",
            affiliation="Humboldt-University Berlin, Institute for Biology",
        ),
    ],
    keywords=["hydrochlorothiazide", "pharmacokinetics", "SBML"],
    docker_image="matthiaskoenig/hctz",
    funding="The funding of the work on the model.",
    description="A model of hydrochlorothiazide.",
    data_license=None,
    first_year=2025,
)
print(release.site_url)
print(release.missing())
```

```text title="Output"
https://matthiaskoenig.github.io/hctz-model/
[]
```

- `title`: the title of the release: the Zenodo record, the citation, the heading of the README and the name of the docs site.
- `repository`: the GitHub repository as `owner/name`; the docs site is `https://<owner>.github.io/<name>/`.
- `doi`: the concept DOI of Zenodo, which cites every version; `None` (the default), an empty or a blank text for a model which has none yet, whose citation ends with `Zenodo.`, whose README and docs show no DOI badge and say below the citation that the DOI follows with the Zenodo record of this first release, and whose app shows no DOI line. The GitHub integration of Zenodo assigns the concept DOI only with the first GitHub release of the repository, so the first release is made without one: a release is refused without a DOI exactly when the release repository has a release already (a tag of a version below the one which is released, `check_doi`), and the error names that release and says to set the concept DOI of its Zenodo record. After the first release, copy the concept DOI from the Zenodo record into the settings (and into the citation of the app, which cites the release) before the next one.
- `authors`: the authors of the citation in order, each with the name as `"Family, Given"`, the ORCID and the affiliation.
- `citation(year=None, markdown=True)`: the citation of the release, the one formatter of it: the authors as `"Family, G."` (the initials of every part of a hyphenated first given name, `"Tautenhahn, H.-M."`, and the first initial of several given names), the last joined with `&`, the year, the title, Zenodo and the DOI, e.g. `König, M. (2026). *A model of hydrochlorothiazide*. Zenodo. https://doi.org/10.5281/zenodo.15427418`. The README and the docs of the release carry it with the year of the build, and the app of a model shows it in its footer, `App(citation=RELEASE.citation(markdown=False))`, the plain text without the emphasis of the title (see [Interactive panels](serve.md#the-app-of-a-model)).
- `keywords`, `funding`, `description`: the Zenodo record (`.zenodo.json`), the docs and the README. `title`, `repository`, `authors`, `keywords`, `docker_image`, `funding`, `description`, `data_license` and `first_year` are required; `missing()` lists the ones which are empty, `data_license=None` and `doi=None` are no missing field (whether a release may lack the DOI depends on its repository, see `doi`).
- `docker_image`: the image which is pushed as `<docker_image>:<version>` and `:latest`. The image of the version is built and pushed while the registry lacks it, a pushed version is never rebuilt and `:latest` is then tagged on the registry from it.
- `data_license`: the license of the data of the model package (its `data/`, which the release copies with the package), required and without a default, so every release states it: `None` for a package without separately licensed data, else a `License` of `sbmlsim.licenses`, `License.CC_BY_4_0` or `License.CC_BY_SA_4_0` (`DATA_LICENSES`); MIT, a license of software, and the value of a license (`"cc-by-4.0"`) are refused. The release writes its text beside the other licenses (`cc-by-4.0.txt`), shows the badge `Data license: CC BY 4.0` and lists `Data` with the licenses of the README, of the index of the docs and of the Zenodo record, and refuses an app of the model whose `licenses` do not name it (see below). Without a data license none of it appears.
- `licenses`: the parts of the release with their licenses, `LicensedPart`s of `part`, `license` and `badge`: the parts every release has (`PART_LICENSES`: `Source Code` MIT, `Documentation` and `Models` CC BY-SA 4.0) and `Data` with a data license. The badges of the licenses (the parts with a `badge`), the licenses of the README and of the index of the docs and the `notes` of the Zenodo record (`.zenodo.json`, whose `license` is one license of every file of the record, MIT, so the notes state the license of every part) read it, so they never disagree; `app_licenses` are the same as `"<part>: <license>"`, the `licenses` of the app of the model.
- `exclude`: paths of the model folder which are not released, by default `TODO.md`, `literature` and `thesis`. An empty `exclude` releases the whole model folder.
- `first_year`: the year of the first release, the start of the copyright.
- `framework`: `sbmlsim` by default, the package the release is built with; the lock of the release must contain it, `release.json` records its version and the release notes say "with sbmlsim <version>". A framework on top of sbmlsim names itself.
- `core_libraries`: `sbmlsim` and `sbmlutils` by default, whose release notes the release notes summarize; `library_owner`: `matthiaskoenig`, the owner of their repositories.
- `archive`: the COMBINE archive the factory writes, a path relative to the root of the project; the build copies it into the release, the models page links it and the GitHub release attaches it, which a release without one is not published with (see [Licenses](licenses.md) for its contents).
- `hook`: the release hook of a framework, see [Frameworks](#frameworks).
- `figure_pages`: the pages of the site with the figures of an action of the project (`Project.actions`), e.g. the figures of a manuscript, `FigurePage(action="manuscript", folder="manuscript", title="Manuscript figures")`: the build runs the action as the step `figures-<folder>` (underscores become hyphens in the task id only) after the reports of the fits, copies the folder it writes into its output (`<folder>/` with its page `index.html` of all figures) into the release repository, the docs workflow copies it into the site and the page `<folder>` of the site, after the page of the fits, shows its figures, see [The pages of the site](#the-pages-of-the-site). The folder is a lower-case name which no other folder or page of a release has (`RESERVED_FOLDERS`).

A project without `release`, with an empty field or a `first_year` which is no positive year cannot be released; the command names the missing fields (`missing()`).

## One-time setup

Once per machine:

- `docker login` with an account which may push the `docker_image`; the buildx plugin of docker (part of Docker Desktop and Docker Engine) tags `:latest` on the registry.
- `gh auth login` with an account which may push to the repository and create its releases.

Once per release repository:

- The repository exists on GitHub (the command does not create it), it may be empty; the command clones it when there is no checkout.
- The GitHub integration of Zenodo is switched on for the repository (Zenodo, account settings, GitHub), so that Zenodo archives every GitHub release under the concept DOI. Zenodo creates the concept DOI with the first GitHub release, so the first release is built with `doi=None`; `.zenodo.json` carries no DOI, Zenodo assigns it on the first deposit.

A release depends on released packages only: the versions of sbmlsim and of the libraries which the lock of the release holds must be on PyPI. A source whose lock takes a package from another index than PyPI is refused when the release is prepared, with an error naming the package, its version and the index, before the release repository is cloned.

## The build

The kind `release` builds the release into the out: it clones the release repository into `out/repository` (from GitHub, or from a checkout given as `repository`, which is only read and only a cache: the clone takes `main` of the release repository, and the clone of an earlier run into the out is fast-forwarded to it; a checkout whose `main` has commits which are not pushed is refused), checks that the source repository of the project is clean, that the version is greater than the last release, that settings without a DOI are the ones of the first release of the repository and that the app of the model cites this release (an app states the year of its release in its footer, so the footer does not change on New Year, and a release in a new year would otherwise stamp the README with one year and leave the footer on the other), that the app the project declares names the data license of a release which has one (one entry of `App.licenses`, the licenses its footer shows, contains the label of the license, e.g. `App(licenses=RELEASE.app_licenses)`, `("Source Code: MIT", "Documentation: CC BY-SA 4.0", "Models: CC BY-SA 4.0", "Data: CC BY 4.0")`; the error names the missing entry; the app of `Project.default_app`, which needs the SBML of the factory, is checked when the factory writes it, so the step `factory` of the build fails for it, and an override of a framework gives its app `licenses=self.default_app_licenses()`), exports the tracked files of the package into `src/`, writes the project files (`pyproject.toml` locked to the versions of the source, the Dockerfile, the workflows, `.zenodo.json`), runs the analyses of the release in its own environment (`uv lock`, `uv sync` and then `python -m sbmlsim.run` with the specs it writes into `specs/`: `factory` first, whose models replace the ones of the exported package, so every analysis and the released models agree, then `simulate`, `simulate` over the draws of the adopted fits when the default variant has their distributions, `report` of the adopted fits and `credibility` of a project with a declaration; beside the specs the workflow of [simrun](simrun.md) of the same analyses, `specs/analysis.yaml`, a task `sbmlsim.<kind>` per spec, which a user of the release runs on one machine with `uv run --group simrun simrun submit specs/analysis.yaml --source model=. --local`, the group `simrun` of the release project installing it), copies their results into `models/`, `figures/`, `simulations/` and `simulations_uncertainty/` (with the static figures in `_figures`), `fit/<fit id>/` and `credibility/`, writes the release notes (the summary of the release written by hand, `release-notes/<version>.md` in the root of the project, then the changes of the core libraries, summarized by the first sentences of the bullets of their release notes or the headings in bold of their paragraphs, the libraries, the data, the models, the experiments, added, removed and changed, an experiment whose serialized definition changed, its simulations, tasks, data, observables or figures, and the adopted fits since the last release), the pages of the site and the README, removes every file no stage wrote and writes the manifest `release.json` with a hash of every file. It commits nothing:

```yaml title="release.yaml"
project: my_model:PROJECT
version: 0.8.0
```

```bash
python -m sbmlsim.run release release.yaml --out results/release
python -m sbmlsim.release build my_model:PROJECT --version 0.8.0 --out results/release
python -m sbmlsim.release publish my_model:PROJECT --version 0.8.0 --out results/release
```

The steps of the build, in order; the first failure stops it:

1. **Checks**, before anything is built: the version, the release metadata, the source repository is clean and, for a run which publishes, docker with its buildx plugin and `gh`.
2. **Build**: the release repository is cloned into `out/repository` and checked (on `main`, up to date, without local commits and without changes which no release made, the version greater than the last tag, every adopted fit with its record), then the export of the package, the project files, the analyses of the run layer, the release notes, the docs and the README, the prune and the manifest `release.json`. The figures of the model are shown by the README and the site: the overview `figures/<name>_model.png` (or `.svg`) of the folder `figures` beside the factory output, and the diagrams which the factory draws beside its models, every SVG of `models` (e.g. the anatomy `<stem>_body.svg` and the schematic `<stem>.svg` of a model of the PBPK library of pkpdsim), the overview of the body with the bodies before the schematic of the compartments (`sbmlsim.release.docs.DIAGRAM_ORDER`); the index embeds the interactive snippet which the factory writes beside a diagram (`<stem>.html`, one `<div>` with the figure, its hover cards and its script, scoped to that `<div>`) instead of its SVG, while the README, which GitHub shows without scripts, keeps the SVG; the models page shows a diagram at the model whose stem is its name or the start of its name followed by `_`. A build of the same spec in the output is built again, so a failed or interrupted build is finished by the next run (`--resume`).

`python -m sbmlsim.release build` takes the project and `--version` and `--out` of the kind and the options `--repository PATH` (a checkout of the release repository to clone from; the clone of the output is fast-forwarded to `origin/main`, one on another branch or with commits of its own is refused), `--framework-path PATH` (a local checkout of the framework instead of the released one, for a test of a framework which is not released yet; such a build is never published), `--workers N` (the simulations, the CPUs of the quota without) and `--resume`. Its exit codes are those of `python -m sbmlsim.run`: 0 done, 2 a bad command line, 3 the build failed and 4 a configuration error (a refused release), its message on stderr.

## The pages of the site

The home page links the app of the model, which runs in its own window, and the page `App` about it, which shows the app as well; the home page shows the interactive diagrams of the model. The pages `Simulations` and `Fit` and the pages of the figures of the release settings (`figure_pages`) show their figures as interactive SVGs: the page holds the SVG of a figure of the reports (every figure of every experiment of the simulation report, by experiment, with its name and its legend, `Figure.caption_text`; the figures of the results of the report of every adopted fit, the goodness of fit, the Bland-Altman plot and the profile likelihood, with the captions of the report) or of the folder of the action (every SVG and every page without an SVG of its own, in the order of their names, with the title and the caption of the page of the same name, `<stem>.html`), and the script of the figures of the site (`docs/figures.js`, the renderer of sbmlsim-core) draws a figure with the script of its spec beside it (`<stem>.spec.js`) again as an interactive SVG when it comes near the viewport: a click on a legend entry hides its curves, a click on a curve selects it and the pointer reads out the point under it. The pages link the reports, which the index of the simulation report shows the same way, every figure in its own size.

## Review, then publish

`publish` is the local step which never runs as a kind. Run it on the output of a build which was reviewed: it checks that the build is still the build of the current source (`matches`: the same version, the same commit of the source, the same framework, every file as it was built; a file changed during the review makes it refuse and the build must be run again), that docker, its buildx plugin and `gh` are ready and that the lock has released packages only, and then builds the Docker image, commits, tags, sets up GitHub Pages, pushes, pushes the image and creates the GitHub release with the release notes and the COMBINE archive. Then a clean checkout of the release repository on `main` is fast-forwarded to the release; one with changes or on another branch is left as it is with a warning.

A publishing which failed half way is finished by running the same command again: every step checks whether it is done already (the commit, the tag, the push, the image, the GitHub release) and is skipped then. If the last commit of the release repository of the output is the release of the version (the tag is missing or at that commit), the build is skipped and the publishing steps resume, even if the source moved on since. The exit codes of `publish`: 0 published, 1 refused or failed, 2 a bad command line and 4 a project which is not loaded.

## Frameworks

A framework on top of sbmlsim names itself and its core libraries in the release settings and contributes the content of its domain through a `ReleaseHook` (`sbmlsim.release.hooks`, `ReleaseSettings.hook`): templates which replace or add to the templates of the release, pages of the site, values of the pages, the data of the page of the credibility (e.g. the evidence of its extensions, shown by the parts `docs/credibility-acceptance.md.j2`, `docs/credibility-uncertainty.md.j2`, `docs/credibility-context.md.j2` and `docs/credibility-sections.md.j2` of its templates), the study a file of the data belongs to (`data_study(data_dir, path)`, by default its folder below the package, `<data dir>/<folder>`) and sections of the release notes. The owner of the GitHub repositories of the core libraries, whose release notes are summarized, is `library_owner`.

A framework registers the hook in the release settings of its projects (`ReleaseSettings.hook`, an object or a reference `module:attribute`; `Project.release_hook()` resolves it), see `sbmlsim.release.hooks`.

## The COMBINE archive

`sbmlsim.release.archive.write_archive(models, out, name=..., copyright=...)` writes the COMBINE archive of the models of a release for a factory: the flat model of a model with submodels, the differential equations of every flat model as markdown and its antimony, the license texts and `<name>.omex` with the README and further models and files.

## simrun

The kind `release` is the task type `sbmlsim.release` of simrun, an unsplit task which builds into its output port, so a workflow can build a release on a cluster; publishing stays a local step, see [simrun](run.md#simrun).
