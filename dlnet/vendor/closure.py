"""Dependency closure of the DLNet code a project wants to copy into its `lib/`.

Same approach as `dlnet/standalone.py`: parse the source of the module that defines the
requested function, collect the names each definition reads from its module scope, and follow
them (module level definitions, `from .x import y` and `from dlnet.x import y`) until nothing
more is needed. Only the definitions that are reached are copied, as source text, so a vendored
file is byte-identical to its origin apart from the header, the import lines (internal imports
become relative imports inside `lib/`) and the removed `@op(...)` registration decorators.

Anything that would still need `dlnet` at run time fails with `VendorError` instead of being
imported silently: a function-local `import dlnet...`, a relative import inside a function, a
module-level `import dlnet...` the code uses, a name that cannot be found.
"""

from __future__ import annotations

import ast
import importlib
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

from .. import __version__
from .common import VendorError

_LINES = re.compile(r"\r\n|\r|\n")
EXPERIMENTAL = (
    "EXPERIMENTAL. DLNet is UNLICENSED: read lib/LICENSES/README.md before redistributing."
)


@dataclass(frozen=True)
class TargetSpec:
    """One thing to vendor: a toolbox function, a zoo block, or an exported standalone model."""

    kind: str  # "toolbox" | "zoo" | "model"
    name: str  # canonical name: "hsi.pca", "zoo.se"
    module: str  # defining dlnet module ("" for a model)
    symbol: str  # name of the definition in `module`
    public_name: str  # name it has in lib/<lib_subpkg>/__init__.py
    lib_subpkg: str  # "hsi", "zoo", "plot", "models", ...
    reference: str = ""
    model_path: Path | None = None
    licence: str = ""  # licence of the source a zoo block was ported from (kept in the header)

    @property
    def canonical(self) -> str:
        """The string `resolve_target` turns back into this spec (stored in the manifest)."""
        return self.name


@dataclass
class VendorFile:
    rel: str  # path inside lib/, POSIX style
    source: str
    origin: str
    symbols: list[str] = field(default_factory=list)
    references: list[str] = field(default_factory=list)


@dataclass
class Bundle:
    files: dict[str, VendorFile] = field(default_factory=dict)
    external_packages: set[str] = field(default_factory=set)
    # package -> public name -> {"file": rel, "symbol": name or ""}
    exports: dict[str, dict[str, dict[str, str]]] = field(default_factory=dict)
    targets: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- target resolution


def _identifier(text: str) -> str:
    name = re.sub(r"\W", "_", text)
    return name if name and not name[0].isdigit() else f"m_{name}"


def _check_model_source(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] == "dlnet":
                    raise VendorError(f"{path} imports dlnet ({a.name}); it is not standalone")
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                raise VendorError(f"{path} uses a relative import; it is not standalone")
            if (node.module or "").split(".")[0] == "dlnet":
                raise VendorError(f"{path} imports dlnet ({node.module}); it is not standalone")


def _resolve_model(text: str, project_dir: Path | None) -> TargetSpec:
    base = Path(project_dir) if project_dir is not None else Path.cwd()
    path = Path(text)
    if not path.is_absolute():
        path = base / path
    if path.is_dir():
        path = path / "model.py"
    if not path.is_file():
        raise VendorError(f"model file not found: {path}")
    _check_model_source(path)
    public = _identifier(path.parent.name if path.name == "model.py" else path.stem)
    try:
        shown = path.relative_to(base).as_posix()
    except ValueError:
        shown = path.as_posix()
    return TargetSpec("model", f"model:{shown}", "", "", public, "models", "", model_path=path)


def resolve_target(name: str, project_dir: Path | None = None) -> TargetSpec:
    """Turn `hsi.pca`, `se`, `zoo.se`, `model:<run>/<design>` or `model <path>` into a spec."""
    text = name.strip()
    for prefix in ("model:", "model "):
        if text.startswith(prefix):
            return _resolve_model(text[len(prefix) :].strip(), project_dir)
    from .. import toolbox

    if text.startswith(toolbox.NN_PREFIX):
        return _resolve_nn(text)
    try:
        entry = toolbox.get(text)
    except KeyError as exc:
        if str(exc.args[0]).startswith("ambiguous"):
            raise VendorError(str(exc.args[0])) from None
    else:
        if entry.domain == toolbox.NN_DOMAIN:  # a bare zoo block name: the older `lib.zoo` form
            return _resolve_zoo(text)
        fn = entry.fn
        module, symbol = fn.__module__, fn.__name__
        if module.split(".")[0] != "dlnet":
            raise VendorError(f"{entry.name} comes from {module}, not from DLNet")
        public = entry.name.split(".", 1)[1] if "." in entry.name else entry.name
        return TargetSpec(
            "toolbox", entry.name, module, symbol, public, entry.domain, entry.citation
        )
    return _resolve_zoo(text)


def _zoo_spec(block: str, canonical: str, package: str) -> TargetSpec:
    from ..zoo import catalog
    from ..zoo import core as zoo_core

    opdef = zoo_core.OPS[block]
    licence = catalog.licence_of(opdef.source) or ""
    reference = f"{opdef.source} (licence of the source: {licence})" if licence else opdef.source
    return TargetSpec(
        "zoo",
        canonical,
        opdef.build.__module__,
        opdef.build.__name__,
        block,
        package,
        reference,
        licence=licence,
    )


def _resolve_zoo(text: str) -> TargetSpec:
    from ..zoo import core as zoo_core

    block = text.removeprefix("zoo.")
    if block not in zoo_core.OPS:
        raise VendorError(
            f"unknown vendor target {text!r}: use a toolbox function (dlnet toolbox list), "
            "a zoo block (dlnet toolbox list --domain nn) or 'model <run>/<design>'"
        )
    return _zoo_spec(block, f"zoo.{block}", "zoo")


def _resolve_nn(text: str) -> TargetSpec:
    """`nn.<op>`: a zoo op under the toolbox name; `from lib.nn import <op>` in the project."""
    from ..zoo import core as zoo_core

    block = text.removeprefix("nn.")
    if block not in zoo_core.OPS:
        raise VendorError(
            f"unknown vendor target {text!r}: there is no zoo op {block!r} "
            "(dlnet toolbox list --domain nn)"
        )
    return _zoo_spec(block, f"nn.{block}", "nn")


# --------------------------------------------------------------------------- source scanning


class _Module:
    """Top-level definitions of one DLNet source file."""

    def __init__(self, name: str):
        try:
            mod = importlib.import_module(name)
        except ImportError as exc:
            raise VendorError(f"could not resolve module {name}: {exc}") from exc
        self.name = name
        self.path = Path(str(mod.__file__))
        self.is_package = self.path.name == "__init__.py"
        self.package = name if self.is_package else name.rpartition(".")[0]
        self.lines = _LINES.split(self.path.read_text(encoding="utf-8"))
        tree = ast.parse("\n".join(self.lines))
        self.future = any(
            isinstance(n, ast.ImportFrom) and n.module == "__future__" for n in tree.body
        )
        self.defs: dict[str, list[ast.stmt]] = {}
        self.conditional: set[str] = set()
        self._scan(tree.body, False)

    def _bind(self, name: str, node: ast.stmt, conditional: bool) -> None:
        if conditional:
            self.conditional.add(name)
        self.defs.setdefault(name, []).append(node)

    def _scan(self, body: list[ast.stmt], conditional: bool) -> None:
        for node in body:
            if isinstance(node, ast.FunctionDef | ast.ClassDef | ast.AsyncFunctionDef):
                self._bind(node.name, node, conditional)
            elif isinstance(node, ast.Assign | ast.AnnAssign | ast.AugAssign):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for t in targets:
                    for n in ast.walk(t):
                        if isinstance(n, ast.Name):
                            self._bind(n.id, node, conditional)
            elif isinstance(node, ast.Import | ast.ImportFrom):
                for a in node.names:
                    self._bind((a.asname or a.name).split(".")[0], node, conditional)
            elif isinstance(node, ast.If | ast.Try):
                for part in ("body", "orelse", "finalbody"):
                    self._scan(getattr(node, part, []), True)
                for handler in getattr(node, "handlers", []):
                    self._scan(handler.body, True)

    def segment(self, node: ast.stmt) -> str:
        """Source text of one definition without its `@op(...)` registration decorator."""
        decos = [d for d in getattr(node, "decorator_list", []) if not _is_op(d)]
        parts = [self.lines[d.lineno - 1 : d.end_lineno] for d in decos]
        parts.append(self.lines[node.lineno - 1 : node.end_lineno])
        return "\n".join("\n".join(p) for p in parts)


def _is_op(d: ast.expr) -> bool:
    f = d.func if isinstance(d, ast.Call) else d
    return isinstance(f, ast.Name) and f.id == "op"


class _Names(ast.NodeVisitor):
    """Names a definition reads from the module scope (parameters and locals excluded)."""

    def __init__(self) -> None:
        self.used: set[str] = set()
        self.scopes: list[set[str]] = []

    def _function(self, node: ast.AST) -> None:
        local = {a.arg for a in ast.walk(node.args) if isinstance(a, ast.arg)}  # type: ignore[attr-defined]
        declared_global: set[str] = set()
        for n in ast.walk(node):
            if isinstance(n, ast.Global):
                declared_global.update(n.names)
            elif isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store | ast.Del):
                local.add(n.id)
            elif isinstance(n, ast.FunctionDef | ast.ClassDef) and n is not node:
                local.add(n.name)
            elif isinstance(n, ast.Import | ast.ImportFrom):
                local.update((a.asname or a.name).split(".")[0] for a in n.names)
        for d in getattr(node, "decorator_list", []):
            self.visit(d)
        args = node.args  # type: ignore[attr-defined]
        every = [*args.posonlyargs, *args.args, *args.kwonlyargs, args.vararg, args.kwarg]
        for expr in [
            *args.defaults,
            *args.kw_defaults,
            *(a.annotation for a in every if a is not None),
            getattr(node, "returns", None),
        ]:
            if expr is not None:
                self.visit(expr)
        self.scopes.append(local - declared_global)
        body = node.body  # type: ignore[attr-defined]
        for child in body if isinstance(body, list) else [body]:
            self.visit(child)
        self.scopes.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_Lambda = _function  # type: ignore[assignment]

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Load) and not any(node.id in s for s in self.scopes):
            self.used.add(node.id)


def _used_names(node: ast.stmt) -> set[str]:
    decos = getattr(node, "decorator_list", None)
    if decos is not None:
        node.decorator_list = [d for d in decos if not _is_op(d)]  # type: ignore[attr-defined]
    try:
        v = _Names()
        v.visit(node)
    finally:
        if decos is not None:
            node.decorator_list = decos  # type: ignore[attr-defined]
    return v.used


# --------------------------------------------------------------------------- the collector


def _lib_rel(module: str) -> str:
    """Where the source of dlnet module `module` lives inside lib/ (POSIX)."""
    parts = module.split(".")
    if parts[:2] == ["dlnet", "toolbox"]:
        rest = parts[2:]
    elif parts[:2] == ["dlnet", "zoo"]:
        rest = ["zoo", *parts[2:]]
    else:
        rest = ["_dlnet", *parts[1:]]
    return "/".join(rest) + ".py"


def relative_import(from_rel: str, to_rel: str) -> tuple[int, str]:
    """(level, module) of the `from <dots><module> import ...` that reaches `to_rel`."""
    src = list(Path(from_rel).parent.parts)
    dst = [*Path(to_rel).parent.parts, Path(to_rel).stem]
    common = 0
    while common < len(src) and common < len(dst) - 1 and src[common] == dst[common]:
        common += 1
    return len(src) - common + 1, ".".join(dst[common:])


class _Collector:
    def __init__(self) -> None:
        self.mods: dict[str, _Module] = {}
        self.done: set[tuple[str, str]] = set()
        self.segments: dict[str, dict[int, str]] = {}  # module -> first line -> text
        self.symbols: dict[str, dict[str, None]] = {}
        # module -> import entries: ("import", name, as) | ("from", module, name, as) |
        #                           ("rel", target module, name, as)
        self.imports: dict[str, set[tuple]] = {}
        self.external: set[str] = set()

    def mod(self, name: str) -> _Module:
        if name not in self.mods:
            self.mods[name] = _Module(name)
        return self.mods[name]

    # -- names -> definitions

    def _absolute(self, m: _Module, node: ast.ImportFrom) -> str:
        if not node.level:
            return node.module or ""
        base = m.package.split(".")
        base = base[: len(base) - (node.level - 1)]
        return ".".join([*base, *([node.module] if node.module else [])])

    def resolve(self, module: str, name: str) -> tuple[str, str]:
        """Follow re-exports (`from .x import y`) until the module that defines `name`."""
        seen: set[tuple[str, str]] = set()
        while True:
            m = self.mod(module)
            nodes = m.defs.get(name)
            if not nodes:
                raise VendorError(f"could not resolve {module}.{name}")
            if name in m.conditional:
                raise VendorError(f"{module}.{name} is defined inside an if/try block")
            if any(not isinstance(n, ast.Import | ast.ImportFrom) for n in nodes):
                return module, name
            node = nodes[0]
            target = self._absolute(m, node) if isinstance(node, ast.ImportFrom) else ""
            if (
                not isinstance(node, ast.ImportFrom)
                or target.split(".")[0] != "dlnet"
                or (module, name) in seen
            ):
                raise VendorError(f"could not resolve {module}.{name} (not a DLNet definition)")
            seen.add((module, name))
            orig = next(a.name for a in node.names if (a.asname or a.name) == name)
            module, name = target, orig

    def need(self, module: str, name: str) -> None:
        module, name = self.resolve(module, name)
        if (module, name) in self.done:
            return
        self.done.add((module, name))
        m = self.mod(module)
        if m.is_package:
            raise VendorError(f"{module}.{name} is defined in a package __init__; cannot vendor")
        for node in [n for n in m.defs[name] if not isinstance(n, ast.Import | ast.ImportFrom)]:
            self._emit(m, name, node)

    def _emit(self, m: _Module, name: str, node: ast.stmt) -> None:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            self._check_local_imports(m, node)
        for used in sorted(_used_names(node)):
            self._use(m, used)
        self.segments.setdefault(m.name, {})[node.lineno] = m.segment(node)
        self.symbols.setdefault(m.name, {})[name] = None

    def _check_local_imports(self, m: _Module, node: ast.stmt) -> None:
        for n in ast.walk(node):
            if isinstance(n, ast.ImportFrom):
                if n.level:
                    raise VendorError(
                        f"{m.name}.{node.name} has a relative import inside its body"  # type: ignore[attr-defined]
                    )
                self._external_or_fail(m, n.module or "", node)
            elif isinstance(n, ast.Import):
                for a in n.names:
                    self._external_or_fail(m, a.name, node)

    def _external_or_fail(self, m: _Module, dotted: str, node: ast.stmt) -> None:
        top = dotted.split(".")[0]
        if top == "dlnet":
            raise VendorError(
                f"{m.name}.{node.name} imports dlnet ({dotted}) inside its body;"  # type: ignore[attr-defined]
                " it would need DLNet at run time"
            )
        self._add_external(top)

    def _add_external(self, top: str) -> None:
        if top and top not in sys.stdlib_module_names and top != "__future__":
            self.external.add(top)

    def _use(self, m: _Module, name: str) -> None:
        nodes = m.defs.get(name)
        if not nodes:  # a builtin, or a name bound at run time
            return
        if name in m.conditional:
            raise VendorError(f"{m.name}.{name} is defined inside an if/try block")
        if any(not isinstance(n, ast.Import | ast.ImportFrom) for n in nodes):
            self.need(m.name, name)
            return
        for node in nodes:
            self._bind_import(m, node, name)

    def _bind_import(self, m: _Module, node: ast.stmt, name: str) -> None:
        entries = self.imports.setdefault(m.name, set())
        if isinstance(node, ast.Import):
            for a in [x for x in node.names if (x.asname or x.name).split(".")[0] == name]:
                self._external_or_fail_module(m, a.name)
                entries.add(("import", a.name, a.asname))
            return
        assert isinstance(node, ast.ImportFrom)
        target = self._absolute(m, node)
        for a in [x for x in node.names if (x.asname or x.name) == name]:
            if target.split(".")[0] == "dlnet":
                final_mod, final_name = self.resolve(target, a.name)
                self.need(final_mod, final_name)
                alias = a.asname or a.name
                entries.add(("rel", final_mod, final_name, None if alias == final_name else alias))
            else:
                self._add_external(target.split(".")[0])
                entries.add(("from", target, a.name, a.asname))

    def _external_or_fail_module(self, m: _Module, dotted: str) -> None:
        if dotted.split(".")[0] == "dlnet":
            raise VendorError(
                f"{m.name} imports {dotted} and the code uses it; it would need DLNet at run time"
            )
        self._add_external(dotted.split(".")[0])


# --------------------------------------------------------------------------- rendering


def _header(origin: str, symbols: list[str], references: list[str]) -> str:
    lines = [
        "# Vendored by `dlnet vendor`: generated file, do not edit by hand.",
        f"# Origin: {origin}",
        f"# DLNet version: {__version__}",
    ]
    if symbols:
        lines.append(f"# Symbols: {', '.join(symbols)}")
    lines.append(f"# Status: {EXPERIMENTAL}")
    lines += [f"# Reference: {r}" for r in references]
    return "\n".join(lines)


def render_imports(rel: str, entries: set[tuple]) -> list[str]:
    """Import lines of one vendored file: plain, third-party `from`, then relative."""
    plain: list[str] = []
    grouped: dict[tuple[int, str], set[str]] = {}
    for e in sorted(entries, key=str):
        alias = f" as {e[-1]}" if e[-1] else ""
        if e[0] == "import":
            plain.append(f"import {e[1]}{alias}")
        elif e[0] == "from":
            grouped.setdefault((0, e[1]), set()).add(f"{e[2]}{alias}")
        else:
            level, mod = relative_import(rel, _lib_rel(e[1]))
            grouped.setdefault((level, mod), set()).add(f"{e[2]}{alias}")
    lines = sorted(plain)
    for (level, mod), names in sorted(grouped.items(), key=lambda kv: (kv[0][0] > 0, kv[0])):
        lines.append(f"from {'.' * level}{mod} import {', '.join(sorted(names))}")
    return lines


def _render(c: _Collector, module: str, references: list[str]) -> VendorFile:
    rel = _lib_rel(module)
    m = c.mod(module)
    body = "\n\n\n".join(c.segments[module][k] for k in sorted(c.segments[module]))
    imports = render_imports(rel, c.imports.get(module, set()))
    head = ["from __future__ import annotations"] if m.future else []
    block = "\n\n".join(["\n".join(part) for part in (head, imports) if part])
    symbols = list(c.symbols[module])
    text = _header(module, symbols, references) + "\n\n"
    text += (block + "\n\n\n" if block else "") + body + "\n"
    return VendorFile(rel, text, module, symbols, list(references))


def _model_file(spec: TargetSpec) -> tuple[VendorFile, set[str]]:
    assert spec.model_path is not None
    source = spec.model_path.read_text(encoding="utf-8")
    tops: set[str] = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            tops.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            tops.add((node.module or "").split(".")[0])
    external = {t for t in tops if t and t not in sys.stdlib_module_names}
    rel = f"models/{spec.public_name}.py"
    origin = f"standalone model.py ({spec.name[len('model:') :]})"
    text = _header(origin, [], []) + "\n\n" + source.replace("\r\n", "\n").replace("\r", "\n")
    return VendorFile(rel, text if text.endswith("\n") else text + "\n", origin), external


def build_closure(specs: list[TargetSpec]) -> Bundle:
    """Collect every definition the `specs` need and render the files of `lib/`."""
    c = _Collector()
    bundle = Bundle(targets=[s.canonical for s in specs])
    final: list[tuple[TargetSpec, str, str]] = []
    for spec in specs:
        if spec.kind == "model":
            vf, external = _model_file(spec)
            if vf.rel in bundle.files:
                raise VendorError(f"two targets would both be lib/{vf.rel}")
            bundle.files[vf.rel] = vf
            bundle.external_packages |= external
            _export(bundle, spec, vf.rel, "")
            continue
        mod, sym = c.resolve(spec.module, spec.symbol)
        c.need(mod, sym)
        final.append((spec, mod, sym))
    for module in c.segments:
        refs: list[str] = []
        for spec, mod, _ in final:
            if mod == module and spec.reference and spec.reference not in refs:
                refs.append(spec.reference)
        vf = _render(c, module, refs)
        bundle.files[vf.rel] = vf
    for spec, mod, sym in final:
        _export(bundle, spec, _lib_rel(mod), sym)
    bundle.external_packages |= c.external
    return bundle


def _export(bundle: Bundle, spec: TargetSpec, rel: str, symbol: str) -> None:
    pkg = bundle.exports.setdefault(spec.lib_subpkg, {})
    entry = {"file": rel, "symbol": symbol}
    if pkg.setdefault(spec.public_name, entry) != entry:
        raise VendorError(f"two targets would both be lib.{spec.lib_subpkg}.{spec.public_name}")
