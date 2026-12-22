# sbmlsim for BioSimulators

This directory contains a standalone adapter for Linux x86-64. Its Python 3.14
environment and lockfile are independent of the sbmlsim package. The container
version always comes from the installed sbmlsim wheel.

## Run an archive

After publication, replace X.Y.Z with the sbmlsim release number. Run the
container with access to the archive and a separate output directory.

```bash
mkdir -p results
docker run --rm --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/experiment.omex:/input.omex:ro" -v "$PWD/results:/results" \
  ghcr.io/matthiaskoenig/biosimulators-sbmlsim:X.Y.Z \
  -i /input.omex -o /results
```

The adapter runs deterministic SBML time courses with CVODE. It supports
SED-ML model changes, an initial time before the output interval, absolute
and relative tolerances, and XPath selections. Species use SBML symbol
semantics. A species with `hasOnlySubstanceUnits=true` reports its amount.
Other species report concentration. BioSimulators-utils handles the archive
manifest, SED-ML data generators, reports, plots and execution logs.
The default outputs include `reports.h5` and `log.yml`. Set
`ALGORITHM_SUBSTITUTION_POLICY=NONE` to require the requested algorithm
and reject unrecognized parameters.

## Test locally

Run from the root of the sbmlsim checkout on Linux x86-64. This tests the
current source against the locked adapter dependencies.

```bash
uv build --wheel --out-dir biosimulators/dist
cd biosimulators
uv sync --locked
uv pip install --no-deps --reinstall-package sbmlsim dist/sbmlsim-*.whl
.venv/bin/python -m pytest -qx
.venv/bin/python cli.py -i /path/to/experiment.omex -o results
```

Use a fresh output directory for the wheel. The unit test archive has a known
analytic solution and checks the numerical values written to HDF5. The
`BioSimulators` workflow in `check` mode also builds a Docker image from the
checkout and runs the upstream test suite at its 0.2 revision. This mode
does not publish anything. The validator uses its own Python 3.12 environment.
The local checks omit Singularity and remote API calls. The upstream registry
performs its own validation after submission.

## Enable publication once

Use the first **new stable release** containing this workflow and the SBML
unit lookup fix. The released 0.88.0 wheel fails the Vilar archive.

1. Choose a GitHub account that will maintain sbmlsim at BioSimulators.
   Set repository Actions secret `BIOSIMULATORS_GITHUB_TOKEN` to a token for
   this account. The [publishing guide](https://docs.biosimulations.org/users/publishing-tools/)
   describes the classic `public_repo` scope. The account must be able to
   create and label issues in `biosimulators/Biosimulators`. The built-in
   repository token handles GHCR and GitHub release assets.
2. Set repository Actions variable `BIOSIMULATORS_MODE` to `image` before
   tagging the release. Alternatively, leave it unset and run the
   `BioSimulators` workflow manually on the released tag with mode `image`.
   Confirm the repository has permission to publish packages.
3. In the settings of the new GHCR package `biosimulators-sbmlsim`, make
   the package public. Run the workflow manually on the same tag with mode
   `validate`. This opens a public validation issue without requesting
   registration. Accept any invitation to the BioSimulators organization
   and check membership of the sbmlsim team. If GitHub dropped the label,
   ask the maintainers to apply `Validate/submit simulator` and grant the
   submitting account labeling access for subsequent releases.
4. After validation succeeds, run mode `submit` on the same tag. The workflow
   edits the validation issue to request registration. The first release
   needs curator approval. Confirm that the issue closes with both
   `Approved` and `Validated`.
5. Set `BIOSIMULATORS_MODE` to `submit`. Subsequent stable tags run the
   adapter workflow after the published installation checks. Keep the token
   current and use an account in the sbmlsim team. Remove the variable to
   disable automatic publication.

## Release behavior and recovery

The workflow resolves the exact PyPI version into the adapter lockfile in
the runner and saves that lockfile alongside the validation report. It
requires at least one passing SED-ML case and no failures. It publishes the
versioned image, adds its registry digest and version to the capabilities
in `biosimulators.json`, and attaches the rendered file to the GitHub release.
Only `validate` and `submit` create or edit an issue. The workflow checks
for the required label and monitors the issue for up to 30 minutes.
A warning about curator approval means publication is still pending.

Rerun the same tag and mode for a transient failure. The workflow reuses
the image, checks the existing release asset and looks up the issue by
author and version before writing. A failed validation can be retried by
editing the same open issue. For code or capability changes, publish a new
version. A failed registry job leaves PyPI and the GitHub release in place.

Keep the capability template in sync with supported algorithms and outputs.
The CLI supplies a legacy NumPy bytes alias for the BioSimulators-utils 0.2.3
report writer. KiSAO 2.34 and BioSimulators-utils 0.2.3 use the legacy
`pkg_resources.resource_filename` to locate package data. The adapter and
validator provide that function with `importlib.resources`. Remove the local
`pkg_resources.py` and the validator's `PYTHONPATH` setting once both upstream
packages migrate. Recheck the NumPy workaround and imghdr backport then.

[Registry submission template](https://github.com/biosimulators/Biosimulators/blob/dev/.github/ISSUE_TEMPLATE/ValidateOrSubmitASimulator.yml)
| [Test suite](https://github.com/biosimulators/Biosimulators_test_suite/tree/0.2)
