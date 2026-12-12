"""The web assets of the models of a project, written with its factory.

`write_assets` is what `sbmlsim.project.Project.create_models` writes after the
factory, unless the project switches it off (`Project.web_app`): every variant
of the model compiled by sbmlsim-core into `<directory>/wasm/<stem>/`
(`model.wasm` and `model.json`, the layout of `sbmlsim-core compile`, `stem`
the name of the SBML file without its suffix) and the app of the model,
`<directory>/<name>_app.html` (`sbmlsim.webapp.page`). They are written from
the SBML the factory just wrote, so the compiled models and the app are always
the ones of the models next to them, also in a rebuild into another directory.

A model which declares no panel and no app gets the panels and the app of
`Project.default_app`, by default the panel of `default_panel`, the time
courses of its species, so every model has an app (a framework overrides it
with the pages it knows of its models); `app_project` is
the project of one SBML file, which `python -m sbmlsim.webapp` writes the app
of.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Final

import libsbml

from sbmlsim.panel import MAX_CURVES, Panel, PanelCurve, PanelSimulation
from sbmlsim.project import Project
from sbmlsim.release.settings import app_license_problem
from sbmlsim.webapp import WASM_DIR
from sbmlsim.webapp.compile import compile_sbml, prepare_sbml, write_compiled
from sbmlsim.webapp.page import write_app

logger = logging.getLogger(__name__)

__all__ = [
    "DEFAULT_END",
    "DEFAULT_PANEL",
    "WASM_DIR",
    "app_project",
    "default_panel",
    "is_web_asset",
    "write_assets",
    "write_wasm",
]

#: the id of the default panel of a model without panels
DEFAULT_PANEL: Final = "species"
#: the end of the simulation of the default panel, in the time unit of the model
DEFAULT_END: Final = 100.0


def default_panel(sbml: Path) -> Panel:
    """Get the panel of a model which declares none: the time courses of its states.

    The curves are the species of the model in their order, the concentration
    of a species in a compartment and the amount of one which has only
    substance units; a model without species shows the parameters and
    compartments its rules set, the ones of rate rules first. At most
    `MAX_CURVES` are shown, labelled by their name. The simulation runs from 0
    to `DEFAULT_END` in the time unit of the model. A hierarchical model is
    read flattened.

    Args:
        sbml: the SBML file of the model.

    Returns:
        The panel `DEFAULT_PANEL`.

    Raises:
        ValueError: if the model has neither species nor rules, nothing which
            changes over time.
    """
    text = prepare_sbml(sbml.read_text(encoding="utf-8"), base_path=sbml.parent)
    doc: libsbml.SBMLDocument = libsbml.readSBMLFromString(text)
    model: libsbml.Model | None = doc.getModel()
    if model is None:
        raise ValueError(f"The model '{sbml}' cannot be read.")
    candidates: list[tuple[str, str]] = []
    for index in range(model.getNumSpecies()):
        species: libsbml.Species = model.getSpecies(index)
        sid = species.getId()
        selection = sid if species.getHasOnlySubstanceUnits() else f"[{sid}]"
        candidates.append((selection, species.getName() or sid))
    kind = "species"
    if not candidates:
        kind = "variables of the rules"
        rules = [model.getRule(i) for i in range(model.getNumRules())]
        for rule in sorted(rules, key=lambda rule: not rule.isRate()):
            element: libsbml.SBase | None = model.getElementBySId(rule.getVariable())
            if isinstance(element, (libsbml.Parameter, libsbml.Compartment)):
                candidates.append(
                    (rule.getVariable(), element.getName() or element.getId())
                )
    if not candidates:
        raise ValueError(
            f"The model '{sbml}' has neither species nor rules to show in a "
            "default panel."
        )
    name = model.getName() or model.getId() or sbml.stem
    shown = (
        f"the {kind}"
        if len(candidates) <= MAX_CURVES
        else f"the first {MAX_CURVES} of {len(candidates)} {kind}"
    )
    return Panel(
        id=DEFAULT_PANEL,
        title=name,
        subtitle=f"{shown} of the model over time",
        curves=tuple(
            PanelCurve(id=sid, label=label) for sid, label in candidates[:MAX_CURVES]
        ),
        simulation=PanelSimulation(end=DEFAULT_END),
    )


def app_project(sbml: Path) -> Project:
    """Get the project of one SBML file, the default panel if it declares none.

    Args:
        sbml: the SBML file.

    Returns:
        The project named after the file, its one variant `model`.
    """
    sbml = sbml.resolve()
    project = Project(name=sbml.stem, root=sbml.parent, variants={"model": sbml})
    return _with_default_panels(project, project)


def _with_default_panels(project: Project, rooted: Project) -> Project:
    """Get the project of the app with the default panels if it declares none.

    The panels of a variant which declares them otherwise are the ones of
    `Project.default_variant_panels`.

    Args:
        project: the project, whose `Project.default_app` gives them.
        rooted: the project of the models the factory wrote, see `_rooted`.
    """
    if not rooted.variants or rooted.load_app() is not None or rooted.panels_of(None):
        return rooted
    panels, app = project.default_app(rooted.variant_path(None))
    variant_panels = project.default_variant_panels(panels, rooted.variants)
    return rooted.replace(panels=panels, app=app, variant_panels=variant_panels)


#: the fields of the project of a rebuild which are bound to its root, see
#: `_rooted`; it carries every other field of `Project` of the package: what
#: the app reads (the declarations of the panels, the populations, the
#: simulator, the experiments of the live figures, the data under the panels
#: and the adopted fits with their records, whose fitted noise the bands of
#: the panels draw) stays in the package
_REBUILD_FIELDS: Final = frozenset({"root", "factory_dir", "variants"})


def _rebuilt(path: Path, factory_dir: Path, directory: Path) -> Path:
    """Get the file of the package an app of a rebuild reads.

    A rebuild writes the directory of the factory only, so a file which lies
    in the directory of the factory is the one the factory wrote into the
    rebuild, and any other file is the one of the package. The rule of the
    variants and of the information figure of a rebuild (`_rooted`).

    Args:
        path: the file in the package.
        factory_dir: the directory of the factory in the package, resolved.
        directory: the directory the factory wrote into, resolved.

    Returns:
        The file in the rebuild, else the path as it is.
    """
    resolved = path.resolve()
    if resolved.is_relative_to(factory_dir):
        return directory / resolved.relative_to(factory_dir)
    return path


def _rooted(project: Project, directory: Path) -> Project:
    """Get the project of the models the factory wrote into a directory.

    A build in place (`directory` is the directory of the factory) is a copy
    of the project, which loads its declarations again (`Project.replace`),
    so a reference to a callable reads the files the factory just wrote; the
    copy resolves its other references again as well (the experiments, the
    fits), which costs little, since their modules stay imported. A rebuild
    writes the layout of the package into another root
    (`Project.create_models`), so the app is written of a project of the
    rebuild: a `Project` of every field of the project but its root, the
    directory of its factory and its variants (`_REBUILD_FIELDS`), so the data
    under the panels and the adopted fits with their records stay the ones of
    the package and the app of a rebuild is the one of the build in place,
    e.g. with the fitted noise of the bands of its panels
    (`Project.fitted_noise`). Its variants and its information figure are the
    files of `_rebuilt`, a file in the directory of the factory the one the
    factory wrote into `directory` and any other the one of the package. The
    information figure is a path relative to the root of the project, so the
    root is the ancestor of `directory` at the depth of the directory of the
    factory in the package, the root of the rebuild, for an information
    figure the factory writes (or none), and the root of the package for one
    it does not write, e.g. a drawing the package tracks; the app reads the
    root for nothing else. The declarations of the app and the panels are
    loaded for the project of the rebuild root in either case, so a reference
    to a callable (`Project.load_app`) reads the files the factory wrote into
    the rebuild. A subclass of `Project` (e.g. the model of pkpdsim) may bind
    more of its paths to its root, which a rebuild does not move, so the
    project of the rebuild is a plain `Project` of the fields of `Project`.
    """
    if project.factory_dir is None:
        return project.replace()
    factory_dir = project.factory_dir.resolve()
    directory = directory.resolve()
    if directory == factory_dir:
        # the declarations are loaded again, of the files the factory just
        # wrote, and not the ones the project loaded before it ran
        return project.replace()
    variants = {
        name: _rebuilt(path, factory_dir, directory)
        for name, path in project.variants.items()
    }
    fields = {
        field: getattr(project, field)
        for field in Project.model_fields
        if field not in _REBUILD_FIELDS
    }
    root = directory
    for _ in factory_dir.relative_to(project.root.resolve()).parts:
        root = root.parent
    rebuild = Project(**fields, root=root, factory_dir=directory, variants=variants)
    app = rebuild.load_app()
    figure = None if app is None else app.information_figure
    if (
        figure is not None
        and _rebuilt(project.root / figure, factory_dir, directory)
        == project.root / figure
    ):
        # a figure of the package: the root of the package, whose directory
        # of the factory the app does not read, with the declarations loaded
        # for the rebuild, so a reference to a callable read the files of the
        # rebuild
        declared: dict[str, Any] = {
            "app": app,
            "panels": rebuild.load_panels(),
            "variant_panels": rebuild.load_variant_panels(),
            "maps": rebuild.load_maps(),
            "live_figures": rebuild.load_live_figures(),
        }
        return Project(
            **{**fields, **declared},
            root=project.root,
            factory_dir=project.factory_dir,
            variants=variants,
        )
    return rebuild


def write_wasm(project: Project, directory: Path) -> list[Path]:
    """Write every variant of a project compiled by sbmlsim-core, see the module.

    Args:
        project: the project, its variants the SBML files to compile.
        directory: the directory, the compiled models go into `wasm/<stem>/`.

    Returns:
        The directories of the compiled variants, in the order of the variants.

    Raises:
        WebAppError: for a variant sbmlsim-core cannot compile.
    """
    written = []
    for path in project.variants.values():
        compiled = compile_sbml(path.read_text(encoding="utf-8"), base_path=path.parent)
        written.append(write_compiled(compiled, directory / WASM_DIR / path.stem))
    return written


def is_web_asset(path: Path) -> bool:
    """Check whether a path below the directory of a factory is a web asset.

    The compiled variants in `wasm/` and the app `<name>_app.html`, which
    `write_assets` writes next to the models.
    """
    return "wasm" in path.parts or path.name.endswith("_app.html")


def _check_app_licenses(project: Project, shown: Project) -> None:
    """Check that the app the factory writes names the license of the data.

    Args:
        project: the project, whose release states the data license.
        shown: the project of the app, see `_with_default_panels`.

    Raises:
        ValueError: if the app does not name the data license of the release.
    """
    app = shown.load_app()
    if project.release is None or app is None:
        return
    problem = app_license_problem(app, project.release)
    if problem is not None:
        raise ValueError(f"The app of '{project.name}' {problem}")


def write_assets(project: Project, directory: Path) -> list[Path]:
    """Write the compiled variants and the app of a project, see the module.

    Args:
        project: the project.
        directory: the directory the factory wrote the models into.

    Returns:
        The written directories of the compiled variants and the app; none
        for a project without model variants.

    Raises:
        ValueError: for an app or a panel the service refuses, and for an app
            which does not name the license of the data of the release of the
            project (`sbmlsim.release.settings.app_license_problem`), also the
            app of `Project.default_app`.
        WebAppError: for a model sbmlsim-core cannot compile.
    """
    if not project.variants:
        logger.info(
            "The project '%s' has no model variants, so it has no web app.",
            project.name,
        )
        return []
    shown = _with_default_panels(project, _rooted(project, directory))
    _check_app_licenses(project, shown)
    written = write_wasm(shown, directory)
    written.append(write_app(shown, directory))
    return written
