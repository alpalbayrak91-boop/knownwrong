"""Match advisories against pinned versions and against the calls in your code. No package is imported or executed."""
from __future__ import annotations

import ast
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import tomllib
import warnings
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

from .infer import OPERATORS, Inference, same_callable, short
from .model import Advisory

LOCKS = ("uv.lock", "pylock.toml", "poetry.lock", "pdm.lock", "Pipfile.lock", "pixi.lock", "requirements.txt",
         "environment.yml", "environment.yaml")
SKIP = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", "site-packages", ".tox", ".nox", "build", "dist"}
_PIN_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*===?\s*(\d[\w.!+]*)(?:\s*(?:;|\Z))")
_NAME_RE = re.compile(r"^\s*([A-Za-z0-9_.\-]+)")


def normalise(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


# ---------------------------------------------------------------- versions

def _pyproject_deps(path: Path) -> tuple[dict[str, str], dict[str, str], set[str]]:
    d = tomllib.loads(path.read_text(errors="replace"))
    proj = d.get("project", {})
    opt = [s for g in proj.get("optional-dependencies", {}).values() if isinstance(g, list) for s in g if isinstance(s, str)]
    run_specs = [s for s in (*proj.get("dependencies", ()), *opt) if isinstance(s, str)]
    grp_specs = [s for g in d.get("dependency-groups", {}).values() if isinstance(g, list) for s in g if isinstance(s, str)]
    run_pins = {normalise(m.group(1)): m.group(2) for s in run_specs if (m := _PIN_RE.match(s))}
    dev_pins = {
        normalise(m.group(1)): m.group(2)
        for s in grp_specs if (m := _PIN_RE.match(s)) and normalise(m.group(1)) not in run_pins
    }
    unpinned = {normalise(m.group(1)) for s in run_specs if not _PIN_RE.match(s) and (m := _NAME_RE.match(s))} - set(run_pins)
    return run_pins, dev_pins, unpinned


def versions_from_file(path: Path) -> dict[str, str]:
    text = path.read_text(errors="replace")
    if path.name == "Pipfile.lock":
        d = json.loads(text)
        return {normalise(n): v["version"].lstrip("=") for sec in ("default", "develop") for n, v in d.get(sec, {}).items()
                if isinstance(v, dict) and str(v.get("version", "")).startswith("==")}
    if path.name in ("uv.lock", "poetry.lock", "pdm.lock", "pylock.toml") or path.name.startswith("pylock."):
        d = tomllib.loads(text)
        return {normalise(p["name"]): p["version"] for p in d.get("package", d.get("packages", [])) if "version" in p}
    if path.name == "pyproject.toml":
        run_pins, dev_pins, _ = _pyproject_deps(path)
        return {**dev_pins, **run_pins}
    if path.name == "pixi.lock":
        out = {}
        for m in re.finditer(r"/([A-Za-z0-9_.\-]+?)-(\d[\w.!+]*)-[\w.]+(?:-[\w.]+)*\.(?:whl|conda|tar\.bz2)", text):
            out[normalise(m.group(1))] = m.group(2)
        return out
    if path.suffix in (".yml", ".yaml"):
        return {normalise(m.group(1)): m.group(2)
                for m in re.finditer(r"^\s*-\s*(?:[\w\-]+::)?([A-Za-z0-9_.\-]+)\s*={1,2}\s*(\d[\w.]*)", text, re.M)}
    return {normalise(m.group(1)): m.group(2)
            for m in re.finditer(r"^\s*([A-Za-z0-9_.\-]+)(?:\[[^\]]*\])?\s*===?\s*(\d[\w.!+]*)", text, re.M)}


def versions_from_python(python: str) -> dict[str, str]:
    code = ("import json, importlib.metadata as m; "
            "print(json.dumps({d.metadata['Name']: d.version for d in m.distributions() if d.metadata['Name']}))")
    r = subprocess.run([python, "-I", "-c", code], capture_output=True, text=True, timeout=60, check=True)
    return {normalise(k): v for k, v in json.loads(r.stdout).items()}


def _is_tool_env(prefix: Path) -> bool:
    """True when running inside an isolated uvx, uv tool, or pipx environment rather than the user's own Python."""
    resolved = prefix.resolve()
    if resolved == Path(sys.base_prefix).resolve():
        return False
    for var in ("UV_CACHE_DIR", "UV_TOOL_DIR", "PIPX_HOME", "PIPX_LOCAL_VENVS"):
        if (val := os.environ.get(var)) and resolved.is_relative_to(Path(val).resolve()):
            return True
    parts = tuple(p.lower() for p in resolved.parts)
    return "pipx" in parts or (
        "uv" in parts
        and ("archive-v0" in parts or any(parts[i:i + 2] in (("uv", "tools"), ("uv", "cache")) for i in range(len(parts) - 1)))
    )


def _env_python(env_dir: Path) -> str | None:
    for py in (env_dir / "bin" / "python", env_dir / "Scripts" / "python.exe", env_dir / "python.exe"):
        if py.exists():
            return str(py)
    return None


def active_python() -> str | None:
    """The interpreter of the active environment, but never the throwaway one this tool may itself be running in."""
    for var in ("VIRTUAL_ENV", "CONDA_PREFIX"):
        if (val := os.environ.get(var)) and not _is_tool_env(Path(val)) and (py := _env_python(Path(val))):
            return py
    own = Path(sys.prefix).resolve()
    if not _is_tool_env(own):
        return sys.executable or shutil.which("python3") or shutil.which("python")
    elsewhere = os.pathsep.join(d for d in os.environ.get("PATH", "").split(os.pathsep)
                                if d and own not in (Path(d).resolve(), *Path(d).resolve().parents))
    return shutil.which("python3", path=elsewhere) or shutil.which("python", path=elsewhere)


def find_versions(root: Path) -> tuple[dict[str, str], str]:
    """Versions for a project directory: a lock file, else its virtual environment, else pyproject pins, else active Python."""
    base = root.resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    for directory in (base, *base.parents):
        if directory != base and directory == tmp_root:
            break
        for name in LOCKS:
            if (directory / name).is_file() and (found := versions_from_file(directory / name)):
                return found, name
        for venv in (directory / ".venv", directory / "venv"):
            if py := _env_python(venv):
                return versions_from_python(py), venv.name
        if (directory / "pyproject.toml").is_file():
            run_pins, _, unpinned = _pyproject_deps(directory / "pyproject.toml")
            if run_pins:
                if unpinned and (py := active_python()):
                    env = {k: v for k, v in versions_from_python(py).items() if k in unpinned}
                    if env:
                        return {**env, **run_pins}, f"pyproject.toml + {py}"
                return run_pins, "pyproject.toml"
        if (directory / ".git").exists():
            break
    py = active_python()
    return (versions_from_python(py), py) if py else ({}, "")


# ---------------------------------------------------------------- calls

@dataclass(frozen=True)
class Call:
    file: str
    line: int
    path: str                 # dotted path as far as it can be resolved from imports, or ".method"
    resolved: bool
    keywords: tuple[tuple[str, object], ...]
    text: str
    types: frozenset[str] = frozenset()     # for a method: possible classes of the object it is called on, see infer.py
    open: bool = False                      # called with **kwargs, so any keyword may be present


UNKNOWN = "<not a literal>"


def _literal(node: ast.expr) -> object:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return UNKNOWN


def calls_in(source: str, file: str) -> tuple[set[str], list[Call]]:
    """(top-level packages imported, calls)"""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = ast.parse(source, filename=file)
    names: dict[str, str] = {}
    packages: set[str] = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                packages.add(a.name.split(".")[0])
                names[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module and not n.level:
            packages.add(n.module.split(".")[0])
            for a in n.names:
                names[a.asname or a.name] = f"{n.module}.{a.name}"

    guess = Inference(tree, names)
    out = []

    def add(n: ast.expr, path: str, resolved: bool, types: frozenset[str] = frozenset()) -> None:
        kws = n.keywords if isinstance(n, ast.Call) else []
        out.append(Call(file, n.lineno, path, resolved, tuple((k.arg, _literal(k.value)) for k in kws if k.arg),
                        ast.unparse(n)[:120], types, any(k.arg is None for k in kws)))

    for n in ast.walk(tree):
        if isinstance(n, ast.Call):
            path = guess.path(n.func)
            if path:
                add(n, path, True)
            elif isinstance(n.func, ast.Attribute):
                add(n, "." + n.func.attr, False, guess.types(n.func.value))
        elif isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and not guess.path(n):
            if types := guess.types(n.value):              # properties: df.T, index.is_monotonic_increasing
                add(n, "." + n.attr, False, types)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Load) and (types := guess.types(n.value)):
            add(n, ".__getitem__", False, types)
        elif isinstance(n, ast.Subscript) and isinstance(n.ctx, ast.Store) and (types := guess.types(n.value)):
            add(n, ".__setitem__", False, types)
        elif isinstance(n, (ast.BinOp, ast.UnaryOp, ast.Compare)):
            pairs = [(n.op, n.left)] if isinstance(n, ast.BinOp) else [(n.op, n.operand)] if isinstance(n, ast.UnaryOp) \
                else list(zip(n.ops, [n.left, *n.comparators], strict=False))
            for op, side in pairs:
                if type(op) in OPERATORS and (types := guess.types(side)):
                    add(n, "." + OPERATORS[type(op)], False, types)
            if isinstance(n, ast.BinOp) and type(n.op) in OPERATORS and (types := guess.types(n.right)):
                add(n, ".__r" + OPERATORS[type(n.op)][2:], False, types)
    return packages, out


def python_sources(paths: Iterable[Path]) -> Iterator[tuple[str, str]]:
    """Python files and the code cells of notebooks."""
    for p in paths:
        files = [p] if p.is_file() else sorted(q for q in p.rglob("*") if q.suffix in (".py", ".ipynb")
                                               and not SKIP & set(q.relative_to(p).parts))
        for f in files:
            text = f.read_text(errors="replace")
            if f.suffix == ".ipynb":
                try:
                    cells = [c for c in json.loads(text).get("cells", []) if c.get("cell_type") == "code"]
                except json.JSONDecodeError:
                    continue
                for i, c in enumerate(cells, 1):
                    src = "".join(c["source"]) if isinstance(c.get("source"), list) else str(c.get("source", ""))
                    src = "\n".join("pass" if re.match(r"\s*[%!?]", x) else x for x in src.splitlines())
                    yield f"{f}#cell{i}", src
            else:
                yield str(f), text


@dataclass(frozen=True)
class Finding:
    advisory: Advisory
    version: str
    level: str                # see LEVELS
    calls: tuple[Call, ...] = ()


LEVELS = {
    "likely": "the affected function is called, and ordinary calls often meet the condition",
    "called": "the affected function is called, but the condition is unusual: read it",
    "maybe": "a method with the same name is called on an object of unknown type",
    "installed": "the installed version is affected, but the function does not seem to be used",
}
ORDER = {k: i for i, k in enumerate(LEVELS)}


def match(a: Advisory, packages: set[str], calls: list[Call]) -> tuple[str, tuple[Call, ...]]:
    if not {s.split(".")[0] for s in a.symbols} & packages:
        return "installed", ()

    def keywords_fit(c: Call) -> bool:
        given = dict(c.keywords)
        return all(given[k] in (v, UNKNOWN) if k in given else c.open for k, v in a.keywords.items())

    def named(c: Call) -> bool:
        if c.resolved:
            return any(same_callable(s, c.path) for s in a.symbols)
        return any(short(s) == t + c.path for s in a.symbols for t in c.types)

    exact = tuple(c for c in calls if named(c) and keywords_fit(c))
    if exact:
        return "called" if a.typical == "rare" else "likely", exact
    methods = {"." + s.rsplit(".", 1)[1] for s in a.symbols}
    loose = tuple(c for c in calls if not c.resolved and not c.types and c.path in methods and keywords_fit(c))
    return ("maybe", loose) if loose else ("installed", ())


def scan(advisories: Iterable[Advisory], versions: dict[str, str], paths: Iterable[Path]) -> tuple[list[Finding], list[str]]:
    """Findings, most certain first, and files that could not be parsed."""
    relevant = [a for a in advisories if not a.withdrawn and a.package in versions and a.affects(versions[a.package])]
    best: dict[str, Finding] = {a.id: Finding(a, versions[a.package], "installed") for a in relevant}
    unreadable = []
    for name, source in python_sources(paths) if relevant else ():
        try:
            packages, calls = calls_in(source, name)
        except (SyntaxError, ValueError, RecursionError):
            unreadable.append(name)
            continue
        for a in relevant:
            level, hits = match(a, packages, calls)
            old = best[a.id]
            if ORDER[level] < ORDER[old.level]:
                best[a.id] = Finding(a, old.version, level, hits)
            elif level == old.level and hits:
                best[a.id] = Finding(a, old.version, level, old.calls + hits)
    return sorted(best.values(), key=lambda f: (ORDER[f.level], f.advisory.package, f.advisory.id)), unreadable


def example_problems(a: Advisory) -> list[str]:
    """The checker must recognise the defect in the example of its own advisory."""
    f = a.path / "example.py"
    if not f.exists():
        return []
    try:
        level, _ = match(a, *calls_in(f.read_text(), "example.py"))
    except SyntaxError as e:
        return [f"example.py: {e}"]
    return [] if level in ("likely", "called") else [
        f"the checker does not find {', '.join(a.symbols)} with keywords {a.keywords} in example.py"]
