# Development

Contributions are welcome. The repository is [matthiaskoenig/sbmlsim](https://github.com/matthiaskoenig/sbmlsim); development happens against the `develop` branch via pull requests.

## Branch model

Two branches are permanent:

- **`develop`** is the default branch and the branch everything is integrated into. The documentation on [matthiaskoenig.github.io/sbmlsim](https://matthiaskoenig.github.io/sbmlsim) is published from it.
- **`main`** tracks the latest published release. It is fast-forwarded to the released commit by the `sync-main` job of the `CI-CD` workflow after the package went to pypi, so `main` and the newest version on pypi always agree. Nothing is developed on `main` and nothing is merged into it by hand.

Work happens on short lived branches off `develop`, which GitHub deletes after the merge. Releases are tagged on `develop`, see [Release](#release).

## Pull requests

Neither branch accepts a direct push, every change goes through a pull request against `develop`. This includes the maintainer, there is no bypass.

A pull request can only be merged once the four required checks are green:

| check   | workflow      | content                                                              |
| ------- | ------------- | -------------------------------------------------------------------- |
| `tests` | `ci-cd.yml`   | the test matrix, python 3.14 on linux and windows, and the plain install, see [continuous integration](#continuous-integration) |
| `ruff`  | `lint.yml`    | `ruff check` and `ruff format --check`, with the ruff of `uv.lock`    |
| `ty`    | `lint.yml`    | `ty check`                                                            |
| `docs`  | `docs.yml`    | the zensical build including the api reference and the agent files    |

Further rules of a pull request:

- conversations have to be resolved before the merge
- an approval is dismissed when new commits are pushed
- the history stays linear, i.e., a pull request is merged with squash or rebase; merge commits are disabled
- the maintainer is the code owner of the repository (`.github/CODEOWNERS`) and is requested for review on every pull request. A pull request of a contributor is therefore reviewed and merged by the maintainer, who has the only write access. The rulesets themselves do not require an approval: on a personal repository a ruleset cannot ask for an approval only from somebody else, and requiring one would block the pull requests of the maintainer, who cannot approve their own. Once a second person has write access, a ruleset requiring an approving review of a code owner can be added

[Auto-merge](https://docs.github.com/pull-requests/collaborating-with-pull-requests/incorporating-changes-from-a-pull-request/automatically-merging-a-pull-request) is enabled for the repository, so a pull request can be queued and is merged as soon as the checks pass and the required approval is there.

### Continuous integration { #continuous-integration }

A pull request and a push to `develop` run the workflows `ci-cd.yml`, `lint.yml` and `docs.yml` (a manual run of `ci-cd.yml` on a branch, `workflow_dispatch`, runs the jobs of a push to `develop` without saving the cache); `main` triggers none of them, it is only fast-forwarded to a released commit of `develop`, whose run tested it. A pull request runs what a merge needs to be safe and fast, the push of the merge to `develop` runs everything, and a release only publishes what that run tested:

| job of `ci-cd.yml`        | pull request                                   | push to `develop`                               | tag                |
| ------------------------- | ---------------------------------------------- | ----------------------------------------------- | ------------------ |
| `test`                    | linux 3.14 in 3 shares, windows 3.14 in 4 shares | as on a pull request, and macos 3.14 in 4 shares and linux 3.15 in 3 shares | no |
| `plain install`           | yes                                            | yes                                             | no                 |
| `tests`                   | the aggregate of the two above                 | the aggregate of the two above                  | no                 |
| `tested on develop`       | no                                             | no                                              | yes                |
| the test suites, the submission, the release, `published install`, `sync-main` | no | no                                    | yes                |

`tests` aggregates the test matrix and the job `plain install` into a single job, so the name of the required check stays the same when the matrix changes. `plain install` runs `scripts/plain_install.py` with the base package to check a scan, a truncated prior and the absence of optional dependencies. It then installs `sbmlsim[io]` and checks a gzip netCDF round trip with `--io`. The job resolves from package metadata, see [Dependencies](#dependencies).

Every leg runs the suite in shares, `--splits N --group i` of [pytest-split](https://github.com/jerry-git/pytest-split), each share in parallel on the cores of its runner, so that no job of the matrix takes more than a few minutes: linux in three shares, windows and macos, whose runners are about twice as slow, in four (a runner of macos has 3 or 5 cores, so its jobs vary the most). Every job pays the setup of its environment and the collection of the whole suite (half a minute on linux, up to a minute on windows) before its share runs, so more shares stop paying off; `UV_COMPILE_BYTECODE` has uv write the bytecode of the environment when it installs it, so the workers of pytest do not compile the same modules again during the collection. The shares are balanced by the durations of the tests in `.test_durations` at the root of the repository; together they run every test, a test without a recorded duration counts with the mean of the others. The durations are the ones of windows, whose shares are the critical path of a pull request, and those of macos for the tests windows skips, the tests of the Slurm executor, which start processes and run on linux and macos only. Every share of windows and macos stores the durations of its tests and uploads them as the artifact `test-durations-<os>-<share>` of its run. The file is written again from the shares of a recent run on `develop` when tests were added or became much faster or slower, i.e. when the shares drift apart:

```bash
gh run download <run id> --pattern 'test-durations-Windows-*' --dir "$TMPDIR/windows"
gh run download <run id> --pattern 'test-durations-macOS-*' --dir "$TMPDIR/macos"
jq -S --indent 4 -n \
    --slurpfile w <(jq -s add "$TMPDIR"/windows/*/test_durations.json) \
    --slurpfile m <(jq -s add "$TMPDIR"/macos/*/test_durations.json) \
    '$w[0] + ($m[0] | with_entries(select(($w[0][.key] // 0) < 0.1)))' > .test_durations
```

`pytest --skip-slow --store-durations --clean-durations` writes it from a local run, whose durations balance the shares of windows less well (its long tests start processes, which takes longer on windows).

macos and python 3.15 run on a push to `develop` only: the runners of macos are shared by all repositories of the account and few, so a job of a pull request waited up to half an hour for one, and python 3.15 rarely fails where 3.14 passes. A failure there therefore shows up in the run of the merge, which stops the release. The jobs of windows turn off the real-time scan of Microsoft Defender first, which otherwise scans every file the tests write and every process they start.

Every job sets up its environment with the action `.github/actions/setup`: uv with its cache of the packages and the interpreters, the python of the job and `uv sync --locked` with the extras of the job, i.e. the versions of `uv.lock`, see [Dependencies](#dependencies). The cache of a repository holds 10 GB and an entry of uv about half a GB, so only the runs of a push to `develop` save the cache, and a pull request restores the entries of `develop`. The key has the os, the python version and the hash of the lock but not the job: the first share of every os and python saves it (jobs of one key would race for it and warn `Unable to reserve cache`), every other job restores it, the jobs of linux with python 3.14 (ty, docs, the test suites) the entry of the test matrix. The jobs run the same commands as a local environment (`pytest`, `ty check`, `zensical build`), the tests against the package installed as a wheel (`uv sync --no-editable`). The release builds the distributions without the cache (`cache: "false"`).

A run of a pull request is cancelled by the next push to it. A push to `develop` is never cancelled, every commit is a group of its own (`concurrency`): a release waits for the run of its commit. The deployment of the documentation is the exception, a newer push to `develop` supersedes it.

Continuous integration is kept small otherwise as well: dependabot proposes its updates once a month, and the matrix tests python 3.14 on every platform and python 3.15 on linux only: h5py publishes no wheels for python 3.15 yet, the job builds it from source against the headers of HDF5 (`libhdf5-dev`). Python 3.15 is tested on every platform locally, see [Testing](#testing), before a pull request is opened.

### Repository policies { #repository-policies }

The protection is implemented with [repository rulesets](https://docs.github.com/repositories/configuring-branches-and-merges-in-your-repository/managing-rulesets/about-rulesets). They are part of the repository in `.github/rulesets/` instead of only living in the web interface, so a change to a policy is reviewed like any other change:

| ruleset                 | applies to | rules                                                                                                                                       |
| ----------------------- | ---------- | ------------------------------------------------------------------------------------------------------------------------------------------- |
| `develop.json`          | `develop`  | pull request required, the four checks above, resolved conversations, linear history, no force push, no deletion. **No bypass, for anybody.** |
| `main.json`             | `main`     | no force push, no deletion, no bypass. The fast-forward of the release workflow needs none, only a force push would be rejected. `main` mirrors `develop`, whose history carries merge commits from before merge commits were disabled, so `main` cannot require a linear history |
| `tags.json`             | all tags   | a tag cannot be deleted or moved, so a release tag keeps pointing at what was released                                                       |

Changing a policy means changing the json and applying it:

```bash
.github/rulesets/apply.sh
```

The script is idempotent: it updates the rulesets which exist and creates the missing ones. It also sets the merge settings of the repository, i.e., auto-merge, delete branch on merge, and squash and rebase as the only merge methods. It needs the [github cli](https://cli.github.com) authenticated as a user with admin permission on the repository.

## Setup development environment

Development needs [uv](https://docs.astral.sh/uv/) and a checkout of the repository:

```bash
git clone https://github.com/matthiaskoenig/sbmlsim.git
cd sbmlsim
```

A single sync creates the virtual environment in `.venv`, installs `sbmlsim` into it in editable mode and adds the complete tooling, in the versions of `uv.lock`:

```bash
uv sync --extra dev --group reference-tests
```

The `reference-tests` group installs independent PEtab and SBML readers to check interoperability. The `dev` extra supplies pytest, ruff, ty, tox with tox-uv, pre-commit, zensical and bump-my-version, so nothing has to be installed separately. The python version is taken from `.python-version` (3.14, the oldest supported version); to work against python 3.15 instead use `uv sync --extra dev --group reference-tests --python 3.15`, which replaces the environment.

The tools are then run either with `uv run <command>`, which uses the environment without activating it, or from the activated environment:

```bash
source .venv/bin/activate        # Linux and macOS
.venv\Scripts\activate           # Windows
```

The commands in this document are written without the `uv run` prefix; prepend it if the environment is not activated.

The last step installs the git hook:

```bash
uv run pre-commit install          # install the hook, once per checkout
uv run pre-commit run --all-files  # check the current state of the repository
```

From now on every commit is checked with ruff (lint and format) and ty, i.e., the same checks that run in continuous integration. On a commit only the changed files are looked at, `--all-files` checks the whole repository and is what a newly added hook should be tried with.

## Dependencies

The environment is resolved from `uv.lock`, which is committed. It pins every package of the environment, i.e. the dependencies, the `reference-tests` group and the tools of `dev` (ruff, ty, pytest, zensical, ...), for linux, macOS and windows, so a local `uv sync` and continuous integration install the same versions and a result can be reproduced. Every job which syncs through the action `.github/actions/setup` runs against the lock, i.e. the test matrix, `ty`, the documentation, the test suites and the submission of a release and the pin of the SBML Test Suite, and the `ruff` check installs the ruff version of the lock (`version-file: uv.lock`), so continuous integration and `uv run ruff` agree.

Three things do not use the lock on purpose. The job `plain install` resolves from `pyproject.toml` as the install of a user does, i.e. the newest releases within the bounds, without the sources (`uv pip install --no-sources .`), so a release of a dependency which breaks sbmlsim shows up there before the lock is moved to it. After a release the job `published install` installs the released version from PyPI as [Installation](installation.md) describes it, with pip and with uv on linux, macOS and windows (Python 3.15 on Linux only), and runs `scripts/plain_install.py` (`scripts/published_install.py`). The tox environments resolve from `pyproject.toml` as well. The release builds and checks the package with `uvx hatch` and `uvx twine`. The lower bounds in `pyproject.toml` are what a user of the library installs against, the lock only records the versions the development runs with.

After changing a dependency in `pyproject.toml` run `uv lock`: the action syncs with `uv sync --locked`, which fails when `pyproject.toml` and the lock disagree, so the change and the `uv lock` which records it go into the same pull request. `uv lock --upgrade` moves every package of the lock to its newest release, `uv lock --upgrade-package <name>` a single one.

Dependabot keeps the lock current: once a month it opens one pull request which bumps the packages of the lock together, with the prefix `build`. Its `versioning-strategy: lockfile-only` only changes `uv.lock`, the lower bounds in `pyproject.toml` are never raised by it and change by hand. The revisions of the ruff and ty hooks in `.pre-commit-config.yaml` are the versions of the lock, which dependabot does not update: when such a pull request moves ruff or ty, raise the revision of the hook to the same version.

## Testing

The tests are written with pytest, tox runs them against every supported python version.

The tox environments are named after the interpreter (`py3.14` and `py3.15`, see `envlist` in `tox.ini`), a single one is run with

```bash
tox r -e py3.14
```

and the complete matrix in parallel with

```bash
tox run-parallel
```

This needs the interpreters to be available, which uv installs with `uv python install 3.14 3.15`; the environment of python 3.15 builds h5py from source, which needs the headers of HDF5 (`libhdf5-dev` on linux). It is the complete test and is run before a pull request is opened: continuous integration runs python 3.14 on linux, windows and (on `develop`) macos and (on `develop`) python 3.15 on linux, without the tests marked `slow`. It does not use tox, it runs `pytest` in an environment of the python of the job, see [continuous integration](#continuous-integration).

To run the tests directly against the development environment use

```bash
pytest                                          # the full suite
pytest -n 0                                     # in one process, e.g. for --pdb
pytest tests/simulation/test_simulation.py                  # a single module
pytest tests/simulation/test_simulation.py::test_timecourse  # a single test
```

The tests run in parallel, `-n auto --dist worksteal` in the `addopts` of `pyproject.toml` gives pytest-xdist one worker per core, and a worker which is idle takes over the tests which wait at a busy one; `-n 0` on the command line runs everything in one process, which the debugger needs.

The `conftest.py` at the root of the repository puts the repository on `sys.path`, so that the tests can import the examples, and adds `--skip-slow`.

Some tests are skipped on purpose: the simulation experiment examples are marked with `pytest.mark.skip` while that part of the package is reworked. The skips are listed with `pytest -rs`.

`tests/examples/test_example_scripts.py` runs the examples as `python -m examples.<module>` in a temporary working directory, so a broken example fails the test suite.

The tests of the panel endpoint of sbmlsim-core compare its answers with the answers of the service of sbmlsim by their bits, on fixtures which sbmlsim writes: a bundle and the answers of the service to requests (`js/test/fixtures/<name>/` of sbmlsim-core, `bundle.json`, `models/` and `service-answers.json`). Each fixture is declared in `tests/data/panel_fixtures/<name>.json`, the project it exports (`ID=MODULE:ATTRIBUTE`) and its requests, which `tests/serve/test_panel_fixture.py` checks. A change of sbmlsim which changes a bundle or an answer writes them again and copies them over the ones of sbmlsim-core, in the pull request of sbmlsim-core which follows it:

```bash
uv run python scripts/panel_fixture.py --all /tmp/panel_fixtures         # every fixture into /tmp/panel_fixtures/<name>
uv run python scripts/panel_fixture.py lobule-bundle /tmp/lobule-bundle  # one fixture
cp -r /tmp/panel_fixtures/* ../sbmlsim-core/js/test/fixtures/
```

The tests marked `slow` are long end-to-end runs, the examples which fit, sample or scan a whole study and take ten seconds and more. They run by default, locally and in tox; continuous integration deselects them with `--skip-slow`, an option of the root `conftest.py`, and lists the 15 slowest of the rest (`--durations=15`), so a test which becomes slow shows up in the log.

```bash
pytest --skip-slow                              # the suite as continuous integration runs it
pytest -m slow                                  # only the slow tests
```

## Linting and formatting

Linting and formatting use [ruff](https://docs.astral.sh/ruff/):

```bash
ruff check     # lint
ruff format    # format
```

The docstring rules (`D`) are enforced for the package, not for `examples/` and `tests/`, which are scripts and fixtures; the model definitions of the examples import the names of `sbmlutils.factory` with a star import, so `F403`/`F405` are ignored there as well, see `.ruff.toml`.

## Type checking

Type checking is performed with [ty](https://docs.astral.sh/ty/):

```bash
uv run ty check
```

ty resolves the imports in the environment of the project, which `uv sync --extra dev --group reference-tests` creates; the `ty` check of continuous integration runs the same command and the pre-commit hook runs it on every commit.

The configuration lives in `[tool.ty]` in `pyproject.toml`. Warnings are treated as errors, so the codebase is kept free of diagnostics. Suppress an unavoidable diagnostic with a rule specific `# ty: ignore[rule-name]` rather than a blanket comment.

The `reference-tests` group supplies independent readers and numerical references for tests. Keep imports of SciPy, lxml, python-libsbml, PEtab and sbmlmath out of `src/sbmlsim`. Use the Rust core for SBML edits and numerical kernels.

## Examples

The examples are runnable scripts in `examples/`, they are not part of the package. They are run as modules from the root of the repository:

```bash
python -m examples.timecourse
python -m examples.demo.demo
```

An example writes what it creates into the current working directory and never opens a window: a plotting example saves its figure to a file. `tests/examples/test_example_scripts.py` runs the example scripts in a temporary directory, so a broken example fails the test suite. See `examples/README.md`.

## Documentation

The documentation is built with [Zensical](https://zensical.org/), the static site generator of the Material for MkDocs authors. The sources are markdown files in `docs/`, the site is configured in `zensical.toml` in the repository root. Nothing rendered is committed: the site is built by the `documentation` workflow on every push and published to [matthiaskoenig.github.io/sbmlsim](https://matthiaskoenig.github.io/sbmlsim) from the `develop` branch.

The documentation workflow installs the `docs` extra with `uv sync --locked --extra docs`. It includes the PEtab SciML authoring tools, Zensical and mkdocstrings. The full `dev` extra includes `docs` as well.

Build the site into `site/`:

```bash
uv run zensical build --clean
```

For writing, the preview rebuilds on save:

```bash
uv run zensical serve
```

The API reference is rendered from the docstrings by [mkdocstrings](https://mkdocstrings.github.io/); a page in `docs/api/` only contains the module directive:

```markdown
# simulation.definition

::: sbmlsim.simulation.definition
```

Docstrings are therefore the place to document functions and classes, the markdown files provide the narrative around them. Adding a module to the reference means adding such a page and an entry to `nav` in `zensical.toml`.

### Code and outputs of the pages { #code-and-outputs }

Every `python` block of a page runs, in the order of the page and in one namespace, as a reader runs it. Below a block the page shows what it prints, in a block titled `Output`, and the charts it creates, as SVG images in `docs/images/outputs/`. Both are generated, never written by hand:

```bash
uv run python scripts/docs_outputs.py              # every page with code
uv run python scripts/docs_outputs.py tutorial.md  # one page
```

A figure is shown when it is a `sbmlsim.plot.Chart` which a name of the block holds or which is the value of its last expression; nothing else is captured. The outputs and images are committed. `tests/docs/test_docs_code.py` runs the code of every page and fails when a page is out of step with it: a block which prints without an output, an output of a block which prints nothing, a missing image or a page with code which is not in `PAGES` of the script. It does not compare the text, whose last digits differ between platforms, so run the script after changing a page or what its code prints. The `documentation` workflow runs the script before it builds the site, so the published pages show the outputs of the code they were built from even when the committed ones fell behind, e.g. the version `installation.md` prints (#447), and a pull request checks that the script runs; a release writes them again, see [Release](#release). A page with code is added to `PAGES`; keep the code of a page fast, the tests run it on every platform.

### Files for agents { #files-for-agents }

Agents and language models read markdown, not rendered html. `scripts/llms_txt.py` writes the files of the [llms.txt convention](https://llmstxt.org/) into the built site, i.e., [llms.txt](https://matthiaskoenig.github.io/sbmlsim/llms.txt) as an annotated index of all pages, [llms-full.txt](https://matthiaskoenig.github.io/sbmlsim/llms-full.txt) with the complete documentation in a single file, and the markdown of every page next to its html (`/creation.md` for `/creation/`). The markdown of the API reference is generated from the docstrings with `inspect`, since the pages themselves only contain the mkdocstrings directive.

```bash
uv run zensical build --clean
uv run python scripts/llms_txt.py
```

The `documentation` workflow runs both steps, so the files are regenerated with every push. `docs/robots.txt` points crawlers at the sitemap and at these files. Zensical will provide agent context files itself at some point, then this script can go.

## Caches

sbmlsim keeps its caches below `~/.cache/sbmlsim` (or `XDG_CACHE_HOME`): the test suites and the parsed unit definitions of pint (`units/`, `SBMLSIM_UNITS_CACHE`, an empty value turns it off), which make `import sbmlsim` about 65 ms faster. Every cache can be deleted at any time.

## Release

The optional [BioSimulators adapter](https://github.com/matthiaskoenig/sbmlsim/tree/develop/biosimulators)
has its own environment. After one-time setup, the release workflow submits each
stable version to BioSimulators once the PyPI installation checks pass.

A release is made from `develop`. Since `develop` only accepts pull requests, the release is prepared on a branch and tagged once that pull request is merged:

1. branch off `develop`: `git switch -c release/x.y.z develop`
2. write the release notes for the version in `release-notes/x.y.z.md`
3. make sure everything passes which continuous integration does not run: `uv run pytest -m slow` (the tests marked `slow`, a couple of minutes), `ruff check` and `uv run ty check`. The rest of the suite runs in the checks of the pull request (python 3.14 on linux and windows) and in the run of its merge on `develop` (every platform and python 3.15), which the tag waits for; a release changes no code, so `tox run-parallel`, the test before a pull request which changes code, is not repeated
4. check the version bump: `uvx bump-my-version bump [major|minor|patch] --dry-run -vv`
5. bump the version: `uvx bump-my-version bump [major|minor|patch]`, which updates `src/sbmlsim/__init__.py` and the version and the date of the release in `CITATION.cff` and commits. It does not create the tag; a squash or rebase merge would rewrite the commit and leave the tag behind on a commit which is not part of `develop`
6. write the outputs of the pages again with the new version, which `installation.md` prints: `uv run python scripts/docs_outputs.py`, and commit them
7. push the branch, open the pull request against `develop` and merge it once the checks are green
8. wait until the run of the merge on `develop` has passed, then tag the merged commit and push the tag:

    ```bash
    git switch develop
    git pull
    # the run of the merge, which starts a few seconds after it
    until run=$(gh run list --workflow ci-cd.yml --branch develop --event push \
        --commit "$(git rev-parse HEAD)" --json databaseId --jq '.[0].databaseId // empty') \
        && [ -n "$run" ]; do sleep 10; done
    gh run watch --exit-status "$run"
    git tag x.y.z
    git push origin x.y.z
    ```

    This starts the `CI-CD` workflow, which publishes to [pypi](https://pypi.org/project/sbmlsim/), creates the GitHub release from `release-notes/x.y.z.md` and fast-forwards `main` to the tagged commit. It does nothing the run on `develop` already did: it does not run the test matrix or the plain install again, the job `tested on develop` checks that the run of the push of the same commit to `develop` passed and stops the release otherwise. Tagged after that run passed, as above, the check takes seconds; a tag pushed earlier works as well, the job then waits for the run. Next to it run the only tests a run on `develop` does not make, the SBML Test Suite, the PEtab test suite and the PEtab SciML test suite against their pins, and the submission to the SBML Test Suite Database is written, which the release attaches; the package is on PyPI a few minutes after the tag. Check the version before pushing, a tag cannot be moved or deleted afterwards.

9. the job `published install` of the workflow installs the release from PyPI as [Installation](installation.md) describes it, with pip and with uv, and runs a scan with it; by hand in a fresh environment:

    ```bash
    uv venv --python 3.14
    uv pip install sbmlsim
    ```

10. once Zenodo has archived the release, update the citation information, i.e., `date-released` in `CITATION.cff` and the version, date and version DOI of the release in the citation of `README.md` and `docs/index.md`. `bump-my-version` only updates the version, not the date and the DOI, which are only known after the release. These changes go in through a pull request like everything else
