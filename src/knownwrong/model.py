"""Load and validate advisories. An advisory is a directory:

    advisories/<package>/KWR-YYYY-NNNN/advisory.toml   what is wrong, when, and who fixed it
                                      /cases.py        evidence that runs (see harness.py)
                                      /rule.py         the condition and the workaround as code (see harness.py)
                                      /example.py      a few lines as a user would write them, printing the wrong value
                                      /measured.json   which releases were found affected, written by measure.py
                                      /tested.json     how rule.py and example.py did, written by measure.py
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

ID = re.compile(r"KWR-(\d{4})-(\d{4,})\Z")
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


WRONG = ("affected", "partial")                    # verdicts of a release, see harness.py
RIGHT = ("fixed", "raises")                        # it no longer returns a wrong value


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
    params: tuple[str, ...] = ()                   # parameter order for binding positional static arguments
    keywords: dict = field(default_factory=dict)   # arguments that must be present for a static match
    method_keywords: dict = field(default_factory=dict)    # per-callable required arguments when symbols mix fit/predict
    exclude_keywords: dict = field(default_factory=dict)  # literal argument values that provably avoid the defect
    exclude_arg_types: dict = field(default_factory=dict) # inferred static argument types that provably avoid the defect
    right_by_chance: str = ""                      # why many inputs that meet the condition still give the right value
    limits: str = ""                               # what the random test of the condition does not cover
    verified: bool = False                         # part of the re-audited core database (others are kept as unverified)
    withdrawn: str = ""                            # time of withdrawal, as in OSV; the entry stays readable but is not reported
    withdrawn_reason: str = ""

    @property
    def measured(self) -> dict | None:
        f = self.path / "measured.json"
        return json.loads(f.read_text()) if f.exists() else None

    @property
    def tested(self) -> dict | None:
        f = self.path / "tested.json"
        return json.loads(f.read_text()) if f.exists() else None

    @property
    def open_problems(self) -> list[str]:
        """Why the text of this advisory is not fully backed by a test yet. Empty: every claim has been executed."""
        return (rule_problems(self.tested, bool(self.right_by_chance)) if (self.path / "rule.py").exists()
                else ["the condition has not been tested"])

    @property
    def fix(self) -> str:
        """"value": a release returns the right value. "error": it raises instead. "": no release contains the fix yet."""
        m = self.measured
        first = m and m["first_fixed"]
        return "" if not first else "error" if m["releases"][first]["verdict"] == "raises" else "value"

    def affected_versions(self) -> list[str]:
        m = self.measured
        return [] if not m else sorted((v for v, r in m["releases"].items() if r["verdict"] in WRONG), key=Version)

    def affects(self, version: str) -> bool | None:
        """True or False if this release is covered by the measurement, None if we do not know."""
        m = self.measured
        if not m:
            return None
        v, rel = Version(version), {Version(k): r["verdict"] for k, r in m["releases"].items()}
        known = {k: x in WRONG for k, x in rel.items() if x in WRONG + RIGHT}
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
    for k in ("symbols", "fixes", "extra_packages", "params"):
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


def _reach(funcs: dict[str, ast.FunctionDef], name: str, seen: set[str] | None = None) -> set[str]:
    """Names of the functions of a file that are used by one of them, directly or not, itself included."""
    seen = set() if seen is None else seen
    if name in funcs and name not in seen:
        seen.add(name)
        for x in ast.walk(funcs[name]):
            if isinstance(x, ast.Name):
                _reach(funcs, x.id, seen)
    return seen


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

    top = set().union(*(_imports(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))) - STDLIB
    if top:
        bad.append(f"module-level imports must come from the standard library: {sorted(top)}")
    for root in ("cases", "expected", "same"):
        for f in sorted(_reach(funcs, root)):
            third = _imports(funcs[f]) - STDLIB
            if third:
                bad.append(f"{root}() must be independent of third-party code, but {f}() imports {sorted(third)}")
    if "observed" in _reach(funcs, "expected"):
        bad.append("expected() must not call observed()")
    for x in ast.walk(funcs["observed"]):
        if isinstance(x, ast.Attribute) and x.attr.startswith("_"):
            bad.append(f"observed() uses a private name: {x.attr}")
        if isinstance(x, ast.Try):
            bad.append("observed() must not catch exceptions")
    if "__version__" in source:
        bad.append("evidence must not look at the package version")
    return bad


def check_rule(source: str) -> list[str]:
    """Rules for rule.py: the condition is computed without any third-party code, the workaround uses the public API."""
    try:
        tree = ast.parse(source, feature_version=(3, 8))
    except SyntaxError as e:
        return [f"rule.py: not valid Python 3.8: {e}"]
    funcs = {n.name: n for n in tree.body if isinstance(n, ast.FunctionDef)}
    bad = [f"rule.py: {n}() is missing" for n in ("sample", "applies") if n not in funcs]
    top = set().union(*(_imports(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom)))) - STDLIB
    if top:
        bad.append(f"rule.py: module-level imports must come from the standard library: {sorted(top)}")
    for name, f in funcs.items():
        if name == "workaround" or name not in _reach(funcs, "sample") | _reach(funcs, "applies"):
            continue
        if third := _imports(f) - STDLIB:
            bad.append(f"rule.py: {name}() must be independent of third-party code, but imports {sorted(third)}")
    for x in ast.walk(funcs["workaround"]) if "workaround" in funcs else ():
        if isinstance(x, ast.Attribute) and x.attr.startswith("_"):
            bad.append(f"rule.py: workaround() uses a private name: {x.attr}")
        if isinstance(x, ast.Try):
            bad.append("rule.py: workaround() must not catch exceptions")
    if "workaround" in funcs and {"expected", "applies"} & _reach(funcs, "workaround"):
        bad.append("rule.py: workaround() must not compute the answer itself or look at applies()")
    if "__version__" in source:
        bad.append("rule.py: must not look at the package version")
    return bad


MIN_EACH = 40                                      # random inputs on each side of the condition
MAX_LUCKY = 0.05                                   # share of inputs that meet the condition and are right by coincidence


CHANCY = 0.9                                       # the same for entries that explain this in right_by_chance


def rule_problems(t: dict | None, right_by_chance: bool = False) -> list[str]:
    """Read tested.json: does the documented condition separate wrong from right, and does the workaround work?"""
    if not t:
        return ["rule.py has not been run"]
    bad = []
    for role, right in (("affected", WRONG if right_by_chance else WRONG[:1]), ("fixed", RIGHT)):
        if role in t and t[role].get("verdict", right[0]) not in right:
            bad.append(f"cases.py gives {t[role]['verdict']!r} on {t[role]['version']}, expected {right[0]!r}")
    on = t["affected"]["rule"]
    if on.get("error"):
        return [f"rule.py failed on {t['affected']['version']}: {on['error'][-300:]}"]
    inside, outside = on["condition"]["applies"], on["condition"]["other"]
    n_in, n_out = sum(inside.values()), sum(outside.values())
    min_each = min(MIN_EACH, max(1, (n_in + n_out) // 10))
    if min(n_in, n_out) < min_each:
        bad.append(f"too few random inputs: {n_in} meet the condition, {n_out} do not, at least {min_each} of each are needed")
    if outside.get("wrong"):
        bad.append(f"the condition is too narrow: {outside['wrong']} of {n_out} inputs that do not meet it are wrong too")
    if n_in and n_in - inside.get("wrong", 0) > (CHANCY if right_by_chance else MAX_LUCKY) * n_in:
        bad.append(f"the condition is too broad: only {inside.get('wrong', 0)} of {n_in} inputs that meet it are wrong")
    if n_out and n_out - outside.get("right", 0) - outside.get("wrong", 0) > MAX_LUCKY * n_out:
        bad.append(f"sample() draws invalid inputs: {outside} for inputs that do not meet the condition")
    n_wrong = inside.get("wrong", 0) + outside.get("wrong", 0)
    loud = n_wrong - on["wrong_without_warning"]
    if loud > MAX_LUCKY * n_wrong:
        bad.append(f"not silent: {loud} wrong results came with a warning")
    around = on["workaround"]
    if around and around.get("right", 0) < sum(around.values()):
        bad.append(f"the workaround fails: {around}")
    if fixed := t.get("fixed"):
        r = fixed["rule"]
        if r.get("error"):
            bad.append(f"rule.py failed on {fixed['version']}: {r['error'][-300:]}")
        else:
            wrong = sum(g.get("wrong", 0) for g in r["condition"].values())
            if wrong:
                bad.append(f"{wrong} random inputs are still wrong on {fixed['version']}, so expected() or sample() is at fault")
            odd = sum(n for k, n in r["condition"]["other"].items() if k not in ("right", "wrong"))
            if odd > MAX_LUCKY * n_out:
                bad.append(f"sample() draws inputs that {fixed['version']} rejects: {r['condition']['other']}")
    ex = t["affected"].get("example")
    if ex is not None:
        if not ex["ok"] or not ex["output"].strip():
            bad.append(f"example.py does not run on {t['affected']['version']}: {ex['output'][-300:]}")
        elif fixed and fixed.get("example", {}).get("output") == ex["output"]:
            bad.append("example.py prints the same on the affected and on the fixed release")
    return bad


def blind_problems(t: dict | None) -> list[str]:
    """Compare a blind text-derived applies()/workaround() against rule.py and expected() on the affected release."""
    if not t or "affected" not in t:
        return []
    blind = t["affected"].get("rule", {}).get("blind")
    if not blind:
        return []
    if blind.get("error"):
        return [f"blind rule failed on {t['affected']['version']}: {blind['error'][-300:]}"]
    bad = []
    dis = blind.get("disagree", {})
    n_dis = dis.get("rule_only", 0) + dis.get("blind_only", 0)
    if n_dis:
        bad.append(
            f"text-derived applies() disagrees with rule.py on {n_dis} of {blind.get('tested', 0)} inputs "
            f"(rule_only={dis.get('rule_only', 0)}, blind_only={dis.get('blind_only', 0)})"
        )
    bwa = blind.get("workaround", {})
    if bwa and bwa.get("right", 0) < sum(bwa.values()):
        bad.append(f"text-derived workaround() fails on {t['affected']['version']}: {bwa}")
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
    if not isinstance(a.verified, bool):
        bad.append("verified must be a boolean")
    if not a.symbols and not a.withdrawn:
        bad.append("name at least one affected function in symbols")
    if any("." not in s for s in a.symbols):
        bad.append("symbols must be fully qualified")
    if not a.issue.startswith("https://") or not a.fixes:
        bad.append("an upstream report and an upstream fix are required")
    if bool(a.withdrawn) != bool(a.withdrawn_reason):
        bad.append("withdrawn and withdrawn_reason belong together")
    if a.fixed < a.reported:
        bad.append("fixed before reported")
    if not (a.path / "cases.py").exists():
        return bad + ["cases.py is missing"]
    bad += check_evidence((a.path / "cases.py").read_text(), a.package)
    if (a.path / "rule.py").exists():
        bad += check_rule((a.path / "rule.py").read_text())
    m = a.measured
    if m and not a.affected_versions():
        bad.append("no affected release in measured.json")
    return bad
