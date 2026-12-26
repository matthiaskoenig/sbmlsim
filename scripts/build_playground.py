"""Bundle the Python simulation package and verified browser dependencies."""

import argparse
import base64
import hashlib
import io
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
import time
import tomllib
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import urlopen

from sbmlsim import __version__
from sbmlsim.console import console

ROOT = Path(__file__).resolve().parents[1]
PYODIDE = "314.0.8"
CORE = "0.100.0"
# npm integrity pins include the Python ABI and the Rust ABI respectively.
PYODIDE_INTEGRITY = "74Wq1kXOC+CCEzAfxuRAO701nAcCMLjf8NrwvWpu8S41dVMXwXmLQ05dYB+F4e46AdnGo0oq7YHSVUpHsoarLQ=="
CORE_INTEGRITY = "aQbZ3QS1Rgjqng3VmU/8WIi53SpgmtSrbgbQDVhD12Y0HAyI9MRdwDQLx2X6jvT55aBYF4ZPAa2ajI1zdo3j5g=="
RUNTIME_FILES = (
    "pyodide.mjs",
    "pyodide.asm.mjs",
    "pyodide.asm.wasm",
    "pyodide-lock.json",
    "python_stdlib.zip",
)
CORE_FILES = (
    "loader.mjs",
    "compile.mjs",
    "calls.mjs",
    "pool.mjs",
    "scan.mjs",
    "petab.mjs",
    "fitproblem.mjs",
    "stepper.mjs",
    "runtime/compiler.wasm",
    "runtime/engine.wasm",
    "runtime/mathlib.wasm",
    "runtime/THIRD_PARTY.md",
    "LICENSE",
)


def _runtime(
    directory: Path, package: str, version: str, integrity: str, files: tuple[str, ...]
) -> None:
    url = f"https://registry.npmjs.org/{package}/-/{package}-{version}.tgz"
    with urlopen(url, timeout=60) as response:
        data = response.read()
    if hashlib.sha512(data).digest() != base64.b64decode(integrity):
        raise ValueError(f"Unexpected digest for {url}")
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
        for name in files:
            member = archive.extractfile(f"package/{name}")
            if member is None:
                raise ValueError(f"Missing runtime file: {name}")
            path = directory / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(member.read())


def _fetch(url: str, attempts: int = 5) -> bytes:
    """Read `url`, again after a pause if the host fails or cannot be reached.

    The hosts of the packages answer a build now and then with an error of the
    server (`503: Backend.max_conn reached`) which the next request no longer
    gets. A request which the host refuses (4xx) is not repeated.
    """
    for attempt in range(1, attempts + 1):
        try:
            with urlopen(url, timeout=90) as response:
                return response.read()
        except HTTPError as error:
            if error.code < 500 or attempt == attempts:
                raise
        except URLError, TimeoutError:
            if attempt == attempts:
                raise
        time.sleep(2**attempt)
    raise AssertionError("unreachable")


def _download(path: Path, url: str, digest: str) -> None:
    if path.exists() and hashlib.sha256(path.read_bytes()).hexdigest() == digest:
        return
    if not url.startswith(
        (
            "https://cdn.jsdelivr.net/",
            "https://files.pythonhosted.org/",
            "https://raw.githubusercontent.com/",
        )
    ):
        raise ValueError(f"Unexpected package source: {url}")
    data = _fetch(url)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Unexpected digest for {url}")
    path.write_bytes(data)


def pyodide_wheels(directory: Path) -> list[str]:
    """Collect the scientific stack from the verified distribution lock."""
    packages = json.loads(
        (directory / "pyodide-lock.json").read_text(encoding="utf-8")
    )["packages"]
    names = {}

    def add(package: str) -> None:
        key = package.replace("_", "-")
        if key in names:
            return
        entry = packages[key]
        name = entry["file_name"]
        url = f"https://cdn.jsdelivr.net/pyodide/v{PYODIDE}/full/{name}"
        _download(directory / name, url, entry["sha256"])
        names[key] = name
        for child in entry["depends"]:
            add(child)

    for name in ("numpy", "pandas", "xarray"):
        add(name)
    return list(names.values())


def project_wheels(directory: Path) -> list[str]:
    """Build the checkout and verify pure Python dependencies against uv.lock."""
    packages = {
        p["name"]: p
        for p in tomllib.loads((ROOT / "uv.lock").read_text(encoding="utf-8"))[
            "package"
        ]
    }
    names = []
    for package in (
        "pint",
        "flexcache",
        "flexparser",
        "platformdirs",
        "typing-extensions",
        "defusedxml",
    ):
        (wheel,) = [
            w for w in packages[package]["wheels"] if w["url"].endswith("-none-any.whl")
        ]
        name = wheel["url"].rsplit("/", 1)[1]
        _download(directory / name, wheel["url"], wheel["hash"].removeprefix("sha256:"))
        names.append(name)
    uv = shutil.which("uv")
    if uv is None:
        raise RuntimeError("Building the browser wheel requires uv.")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run([uv, "build", "--wheel", "--out-dir", tmp], cwd=ROOT, check=True)
        (local,) = Path(tmp).glob("sbmlsim-*-py3-none-any.whl")
        shutil.copyfile(local, directory / local.name)
        names.append(local.name)
    return names


def _examples(directory: Path) -> None:
    """Bundle the Python cells and the PEtab example fetched by its cell."""
    examples = ROOT / "examples" / "playground"
    snippets = {
        label: (examples / f"{stem}.py.txt").read_text(encoding="utf-8")
        for label, stem in (
            ("Repressilator", "repressilator"),
            ("Midazolam doses", "midazolam"),
            ("Dose scan", "dose_scan"),
            ("PEtab fit", "petab"),
        )
    }
    (directory / "examples.json").write_text(json.dumps(snippets), encoding="utf-8")
    shutil.copyfile(examples / "upload.py.txt", directory / "upload.py")
    problem = examples.parent / "petab" / "Perelson_Science1996"
    files = {
        file.name: file.read_text(encoding="utf-8")
        for file in sorted(problem.iterdir())
        if file.suffix in {".yaml", ".tsv", ".xml"}
    }
    (directory / "perelson.json").write_text(json.dumps(files), encoding="utf-8")


def build(directory: Path) -> None:
    """Create the local runtime and example manifest beside the editor."""
    directory.mkdir(parents=True, exist_ok=True)
    _runtime(directory, "pyodide", PYODIDE, PYODIDE_INTEGRITY, RUNTIME_FILES)
    _runtime(directory / "core", "sbmlsim-core", CORE, CORE_INTEGRITY, CORE_FILES)
    _download(
        directory / "pyodide-LICENSE.txt",
        f"https://raw.githubusercontent.com/pyodide/pyodide/{PYODIDE}/LICENSE",
        "1f256ecad192880510e84ad60474eab7589218784b9a50bc7ceee34c2b91f1d5",
    )
    _download(
        directory / "cpython-LICENSE.txt",
        "https://raw.githubusercontent.com/python/cpython/v3.14.2/LICENSE",
        "b0e25a78cffb43f4d92de8b61ccfa1f1f98ecbc22330b54b5251e7b6ba010231",
    )
    _examples(directory)
    shutil.copyfile(ROOT / "scripts" / "playground_runner.py", directory / "runner.py")
    manifest = {
        "pyodideVersion": PYODIDE,
        "pyodide": PYODIDE,
        "core": CORE,
        "version": __version__,
        "wheels": pyodide_wheels(directory) + project_wheels(directory),
        "commit": os.getenv("GITHUB_SHA"),
    }
    (directory / "runtime.json").write_text(json.dumps(manifest), encoding="utf-8")
    console.print(f"Built sbmlsim {__version__} for Pyodide {PYODIDE} in {directory}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "site/playground")
    build(parser.parse_args().output)
