"""Load and validate advisories. An advisory is a directory:

    advisories/<package>/KWR-YYYY-NNNN/advisory.toml   what is wrong, when, and who fixed it
                                      /cases.py        evidence that runs (see harness.py)
                                      /measured.json   which releases were found affected, written by measure.py
"""
from __future__ import annotations

import ast
import json
import re
import sys
import tomllib
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from packaging.version import Version

ID = re.compile(r"KWR-(\d{4})-(\d{4,})$")
KINDS = (
    "wrong rows or labels", "wrong aggregate", "wrong statistic", "wrong probability", "wrong date or time",
    "wrong conversion", "wrong join or match", "wrong numeric value", "wrong algebra", "wrong graph result",
)
TYPICAL = ("most", "some", "rare")                 # more than half, 5 to 50 percent, less than 5 percent of calls
# Evidence must be independent of third-party code and must not reach out of its process.
STDLIB = frozenset(sys.stdlib_module_names) - {
    "asyncio", "ctypes", "ftplib", "http", "imaplib", "multiprocessing", "poplib", "smtplib", "socket", "socketserver",
    "ssl", "subprocess", "telnetlib", "urllib", "webbrowser", "xmlrpc",
}


class AdvisoryError(ValueError):
    pass


@dataclass(frozen=True)
class Advisory:
    id: str
    package: str
    title: str
    symbols: tuple[str, ...]
    condition: str
    consequence: str
    kind: str
    typical: str                                   # how often an ordinary call meets the condition, see TYPICAL
    issue: str
    fixes: tuple[str, ...]
    reported: date
    fixed: date
    path: Path
    workaround: str = ""
    extra_packages: tuple[str, ...] = ()
    keywords: dict = field(default_factory=dict)   # keyword arguments that must be present for a static match
    withdrawn: str = ""

    @property
    def measured(self) -> dict | None:
        f = self.path / "measured.json"
        return json.loads(f.read_text()) if f.exists() else None

    def affected_versions(self) -> list[str]:
        m = self.measured
        return [] if not m else sorted((v for v, r in m["releases"].items() if r["verdict"] in ("affected", "partial")),
                                       key=Version)

    def affects(self, version: str) -> bool | None:
        """True or False if this release is covered by the measurement, None if we do not know."""
        m = self.measured
        if not m:
            return None
        v, rel = Version(version), {Version(k): r["verdict"] for k, r in m["releases"].items()}
        known = {k: x in ("affected", "partial") for k, x in rel.items() if x in ("affected", "partial", "fixed")}
        if v in known:
            return known[v]
        if not known:
            return None
        below, above = [k for k in known if k < v], [k for k in known if k > v]
        if below and above:                       # between two measured releases that agree
            a, b = known[max(below)], known[min(above)]
            return a if a == b else None
        if not above:                             # newer than everything measured
            return False if not known[max(below)] else None
        return None                               # older than everything measured


def load(path: Path) -> Advisory:
    d = tomllib.loads((path / "advisory.toml").read_text())
    unknown = set(d) - (set(Advisory.__dataclass_fields__) - {"path"})
    if unknown:
        raise AdvisoryError(f"{path}: unknown fields {sorted(unknown)}")
    for k in ("symbols", "fixes", "extra_packages"):
        d[k] = tuple(d.get(k, ()))
    try:
        return Advisory(path=path, **d)
    except TypeError as e:
        raise AdvisoryError(f"{path}: {e}") from None


def load_all(root: Path) -> list[Advisory]:
    return sorted((load(p.parent) for p in root.glob("*/KWR-*/advisory.toml")), key=lambda a: a.id)


def _imports(node: ast.AST) -> set[str]:
    out = set()
    for x in ast.walk(node):
        if isinstance(x, ast.Import):
            out |= {n.name.split(".")[0] for n in x.names}
        elif isinstance(x, ast.ImportFrom):
            out.add((x.module or "").split(".")[0])
    return out


def check_evidence(source: str, package: str) -> list[str]:
    """Rules that can be read off the source of cases.py. The most important one: expected() is independent."""
    try:
        tree = ast.parse(source, feature_version=(3, 8))
    except SyntaxError as e:
        return [f"not valid Python 3.8: {e}"]
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    bad = [f"{n}() is missing" for n in ("cases", "observed", "expected") if n not in funcs]
    if bad:
        return bad

    def reach(name: str, seen: set[str]) -> set[str]:
        if name in funcs and name not in seen:
            seen.add(name)
            for x in ast.walk(funcs[name]):
                if isinstance(x, ast.Name):
                    reach(x.id, seen)
        return seen

    top = set().union(*(_imports(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))) - STDLIB
    if top:
        bad.append(f"module-level imports must come from the standard library: {sorted(top)}")
    for root in ("cases", "expected", "same"):
        for f in sorted(reach(root, set())):
            third = _imports(funcs[f]) - STDLIB
            if third:
                bad.append(f"{root}() must be independent of third-party code, but {f}() imports {sorted(third)}")
    if "observed" in reach("expected", set()):
        bad.append("expected() must not call observed()")
    for x in ast.walk(funcs["observed"]):
        if isinstance(x, ast.Attribute) and x.attr.startswith("_"):
            bad.append(f"observed() uses a private name: {x.attr}")
        if isinstance(x, ast.Try):
            bad.append("observed() must not catch exceptions")
    if "__version__" in source:
        bad.append("evidence must not look at the package version")
    return bad


def validate(a: Advisory) -> list[str]:
    bad = []
    if not ID.match(a.id):
        bad.append("id must look like KWR-2026-0001")
    if a.path.name != a.id or a.path.parent.name != a.package:
        bad.append("directory must be advisories/<package>/<id>")
    if a.kind not in KINDS:
        bad.append(f"unknown kind {a.kind!r}")
    if not (10 <= len(a.title) <= 130):
        bad.append("title must have 10 to 130 characters")
    if a.typical not in TYPICAL:
        bad.append(f"typical must be one of {', '.join(TYPICAL)}")
    if any("." not in s for s in a.symbols):
        bad.append("symbols must be fully qualified")
    if not a.issue.startswith("https://") or not a.fixes:
        bad.append("an upstream report and an upstream fix are required")
    if a.fixed < a.reported:
        bad.append("fixed before reported")
    if not (a.path / "cases.py").exists():
        return bad + ["cases.py is missing"]
    bad += check_evidence((a.path / "cases.py").read_text(), a.package)
    m = a.measured
    if m and not a.affected_versions():
        bad.append("no affected release in measured.json")
    return bad
