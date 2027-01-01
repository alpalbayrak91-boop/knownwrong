"""Find out which releases are affected by running the evidence on them, instead of copying ranges from changelogs.

For every release of a package that still installs from a wheel, a fresh environment is created with uv, with
dependencies resolved as of the time of that release (``--exclude-newer``). Each evidence file runs inside it in its
own process, through harness.py, which needs nothing but the standard library. Nothing is compiled and no package code
runs at install time.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.utils import parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .model import RIGHT, WRONG, Advisory

HARNESS = Path(__file__).with_name("harness.py")
PYTHONS = [f"3.{m}" for m in range(8, 15)]
# Dependencies are resolved as of the release date plus this many days. The later steps are only used if the first
# fails, which happens when a dependency did not publish wheels yet.
SETTLE = (60, 400, 1200)


@dataclass(frozen=True)
class Release:
    version: str
    python: str
    uploaded: datetime


def _default_python(day: datetime) -> str:
    """For pure-Python and abi3 wheels: a Python that was current, not brand new, at release time."""
    for limit, py in (("2021-06", "3.8"), ("2023-01", "3.10"), ("2024-06", "3.11"), ("2026-01", "3.12")):
        if day.strftime("%Y-%m") < limit:
            return py
    return "3.13"


def releases(package: str) -> list[Release]:
    """Final, unyanked releases with a wheel for x86-64 Linux, oldest first, each with the Python to test it on."""
    with urllib.request.urlopen(f"https://pypi.org/pypi/{package}/json", timeout=60) as r:
        data = json.load(r)["releases"]
    out = []
    for text, files in data.items():
        try:
            v = Version(text)
        except InvalidVersion:
            continue
        if v.is_prerelease or v.is_devrelease:
            continue
        tagged: dict[str, datetime] = {}
        generic, days, requires = False, [], SpecifierSet()
        for f in files:
            if f["packagetype"] != "bdist_wheel" or f.get("yanked"):
                continue
            day = datetime.fromisoformat(f["upload_time_iso_8601"].replace("Z", "+00:00"))
            days.append(day)
            requires = SpecifierSet(f.get("requires_python") or "")
            for t in parse_wheel_filename(f["filename"])[3]:
                linux = "linux" in t.platform and t.platform.endswith("x86_64") and "musl" not in t.platform
                linux = linux or t.platform == "any"
                if not linux:
                    continue
                m = re.fullmatch(r"cp3(\d+)", t.interpreter)
                if m and t.abi != "abi3" and not t.abi.endswith("t"):
                    py = f"3.{m.group(1)}"
                    tagged[py] = min(day, tagged.get(py, day))     # wheels for a new Python can arrive months later
                elif t.abi in ("abi3", "none"):
                    generic = True
        if not days:
            continue
        ok = [p for p in PYTHONS if requires.contains(p + ".9")]
        if set(tagged) & set(ok):
            py = max(set(tagged) & set(ok), key=PYTHONS.index)
        elif generic and ok:
            want = _default_python(min(days))
            py = want if want in ok else min(ok, key=lambda p: abs(PYTHONS.index(p) - PYTHONS.index(want)))
        else:
            continue
        out.append(Release(text, py, max(min(days), tagged.get(py, min(days)))))
    return sorted(out, key=lambda r: Version(r.version))


def environment(package: str, rel: Release, extra: Iterable[str], where: Path) -> str | None:
    """Create an environment for one release. Returns an error message, or None on success."""
    if not shutil.which("uv"):
        return "uv is not installed (https://docs.astral.sh/uv/)"
    made = subprocess.run(["uv", "venv", "-q", "--python", rel.python, "--managed-python", str(where)],
                          capture_output=True, text=True)
    if made.returncode:
        return made.stderr.strip()[-800:] or f"exit code {made.returncode}"
    error = None
    for days in SETTLE:
        cutoff = min(rel.uploaded + timedelta(days=days), datetime.now(UTC)).strftime("%Y-%m-%dT%H:%M:%SZ")
        cmd = ["uv", "pip", "install", "-q", "--python", str(where / "bin" / "python"), "--only-binary", ":all:",
               "--exclude-newer", cutoff, f"{package}=={rel.version}", *extra]
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode == 0:
            return None
        error = error or r.stderr.strip()[-800:] or f"exit code {r.returncode}"
    return error


ENV = {"PATH": "/usr/bin:/bin", "HOME": tempfile.gettempdir(), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
       "POLARS_MAX_THREADS": "2", "PYTHONHASHSEED": "0"}


def _run(python: Path, file: Path, timeout: int, *rule: str, flag: str = "--rule") -> dict:
    """One evidence file in one fresh interpreter. Packages keep global state (caches, options, registered categories),
    so evidence that shares a process with other evidence can change its verdict."""
    try:
        args = [flag, str(file), *rule] if rule or flag != "--rule" else [str(file)]
        r = subprocess.run([str(python), "-B", str(HARNESS), *args], capture_output=True, text=True,
                           timeout=timeout, env=ENV, cwd=tempfile.gettempdir())
        out, note = r.stdout, r.stderr.strip()[-300:] or f"exit code {r.returncode}"
    except subprocess.TimeoutExpired:
        out, note = "", "timeout"
    for line in out.splitlines():
        if line.startswith("KNOWNWRONG "):
            d = json.loads(line[len("KNOWNWRONG "):])
            d.pop("file", None)
            return d
    return {"tested": 0, "error": note} if rule else {"verdict": "broken", "error": note, "cases": []}


def _example(python: Path, file: Path, timeout: int = 120) -> dict:
    """What the example prints, warnings included."""
    try:
        r = subprocess.run([str(python), "-B", str(file)], capture_output=True, text=True, timeout=timeout, env=ENV,
                           cwd=tempfile.gettempdir())
    except subprocess.TimeoutExpired:
        return {"ok": False, "output": "timeout"}
    return {"ok": r.returncode == 0, "output": (r.stdout if r.returncode == 0 else r.stdout + r.stderr)[-1500:]}


def probe(a: Advisory, variants: Path) -> list[tuple[str, dict]]:
    """Run variants() on the last affected and the first fixed release: which neighbouring calls does the fix change?"""
    known, out = {r.version: r for r in releases(a.package)}, []
    for v in rule_releases(a):
        box = Path(tempfile.mkdtemp(prefix="kw-"))
        try:
            error = environment(a.package, known[v], a.extra_packages, box / "env") if v in known else "not on PyPI any more"
            out.append((v, {"variants": [], "error": error} if error else
                        _run(box / "env" / "bin" / "python", variants.resolve(), 600, flag="--variants")))
        finally:
            shutil.rmtree(box, ignore_errors=True)
    return out


def rule_releases(a: Advisory) -> list[str]:
    """The release that rule.py and example.py are tested on, and the first one after it that is no longer wrong."""
    m = a.measured
    return [v for v in (m["example_release"], m["first_fixed"]) if v] if m else []


def _resolve_blind(blind: Path | None, aid: str) -> Path | None:
    if not blind:
        return None
    if blind.is_dir():
        f = blind / f"{aid}.py"
        return f if f.exists() else None
    return blind


def test_rules(
    package: str,
    advisories: list[Advisory],
    n: int = 400,
    seed: int = 1,
    sampler: Path | None = None,
    blind: Path | None = None,
) -> dict:
    """{advisory id: {"affected": {...}, "fixed": {...}}} for advisories that have a rule.py."""
    todo = [a for a in advisories if (a.path / "rule.py").exists() and rule_releases(a)]
    known = {r.version: r for r in releases(package)} if todo else {}
    jobs: dict[tuple[str, tuple[str, ...]], list[tuple[Advisory, str]]] = {}
    for a in todo:
        for v, role in zip(rule_releases(a), ("affected", "fixed"), strict=False):
            jobs.setdefault((v, a.extra_packages), []).append((a, role))
    out: dict[str, dict] = {a.id: {} for a in todo}

    def one(python: Path, a: Advisory, role: str, version: str) -> None:
        d = a.path.resolve()
        bfile = _resolve_blind(blind, a.id) if role == "affected" else None
        extra_args: list[str] = []
        if sampler or bfile:
            extra_args.append(str(sampler.resolve()) if sampler else "")
        if bfile:
            extra_args.append(str(bfile.resolve()))
        out[a.id][role] = {"version": version, "verdict": _run(python, d / "cases.py", 180)["verdict"],
                           "rule": _run(python, d / "cases.py", 600, str(d / "rule.py"), str(n), str(seed), *extra_args)}
        if (d / "example.py").exists():
            out[a.id][role]["example"] = _example(python, d / "example.py")

    for (version, extra), group in jobs.items():
        box = Path(tempfile.mkdtemp(prefix="kw-"))
        try:
            error = environment(package, known[version], extra, box / "env") if version in known else "not on PyPI any more"
            if error:
                for a, role in group:
                    out[a.id][role] = {"version": version, "rule": {"tested": 0, "error": error}}
                continue
            with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
                list(pool.map(lambda x: one(box / "env" / "bin" / "python", *x, version), group))  # noqa: B023
        finally:
            shutil.rmtree(box, ignore_errors=True)
        print(f"{package} {version}: rules of {len(group)} advisories", file=sys.stderr, flush=True)
    return out


def measure(package: str, advisories: list[Advisory], rels: list[Release], keep_cases: bool = True) -> dict:
    """{advisory id: {version: result}} for the given releases of one package."""
    out: dict[str, dict] = {a.id: {} for a in advisories}
    groups: dict[tuple[str, ...], list[Advisory]] = {}
    for a in advisories:
        groups.setdefault(a.extra_packages, []).append(a)
    for rel in rels:
        for extra, group in groups.items():
            box = Path(tempfile.mkdtemp(prefix="kw-"))
            try:
                error = environment(package, rel, extra, box / "env")
                files = [(a.path / "cases.py").resolve() for a in group]
                if error:
                    results = [{"verdict": "noenv", "error": error, "cases": []} for _ in files]
                else:
                    with ThreadPoolExecutor(os.cpu_count() or 1) as pool:
                        results = list(pool.map(lambda f: _run(box / "env" / "bin" / "python", f, 180), files))  # noqa: B023
                for a, res in zip(group, results, strict=True):
                    res["python"] = res.get("python", rel.python)
                    if not keep_cases:
                        res.pop("cases", None)
                    out[a.id][rel.version] = res
            finally:
                shutil.rmtree(box, ignore_errors=True)
        done = {v: sum(1 for a in advisories if out[a.id].get(rel.version, {}).get("verdict") == v)
                for v in (*WRONG, *RIGHT, "imprecise", "missing", "broken", "noenv")}
        print(f"{package} {rel.version} (Python {rel.python}): "
              + ", ".join(f"{n} {v}" for v, n in done.items() if n), file=sys.stderr, flush=True)
    return out


def merge(parts: Iterable[dict], advisories: list[Advisory], run_url: str = "") -> list[str]:
    """Combine shard results into advisories/<package>/<id>/measured.json. Returns problems that need a human."""
    found: dict[str, dict] = {}
    for p in parts:
        for aid, rel in p.items():
            found.setdefault(aid, {}).update(rel)
    problems = []
    for a in advisories:
        rel = found.get(a.id)
        if not rel:
            continue
        rel = dict(sorted(rel.items(), key=lambda kv: Version(kv[0])))
        tested = {v: r for v, r in rel.items() if r["verdict"] in WRONG + RIGHT}
        bad = [v for v, r in rel.items() if r["verdict"] == "imprecise"]
        hit = [v for v, r in tested.items() if r["verdict"] in WRONG]
        if bad:
            problems.append(f"{a.id}: near misses are wrong on {', '.join(bad)}")
        if not hit:
            problems.append(f"{a.id}: no affected release found")
            continue
        last = hit[-1]
        shown = next((v for v in reversed(hit) if tested[v]["verdict"] == "affected"), last)
        after = [v for v in tested if Version(v) > Version(last)]
        (a.path / "measured.json").write_text(json.dumps({
            "first_affected": hit[0], "last_affected": last, "first_fixed": after[0] if after else None,
            "oldest_measured": next(iter(tested)), "newest_measured": list(tested)[-1],
            "oldest_is_affected": next(iter(tested)) == hit[0],
            "platform": "linux-x86_64", "run": run_url,
            "releases": {v: {"verdict": r["verdict"], "python": r["python"]} for v, r in rel.items()},
            "example_release": shown,
            "example": [{k: c[k] for k in ("name", "trigger", "outcome", "observed", "expected", "warnings") if k in c}
                        for c in rel[shown]["cases"]],
        }, indent=1) + "\n")
    return problems


def shard(rels: list[Release], index: int, count: int) -> list[Release]:
    return rels[index::count]
