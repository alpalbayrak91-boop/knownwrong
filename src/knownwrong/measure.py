"""Find out which releases are affected by running the evidence on them, instead of copying ranges from changelogs.

For every release of a package that still installs from a wheel, a fresh environment is created with uv, with
dependencies resolved as of the time of that release (``--exclude-newer``). The evidence files run inside it through
harness.py, which needs nothing but the standard library. Nothing is compiled and no package code runs at install time.
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

from packaging.specifiers import SpecifierSet
from packaging.utils import parse_wheel_filename
from packaging.version import InvalidVersion, Version

from .model import Advisory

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


def _run(python: Path, files: list[Path], timeout: int) -> dict[str, dict]:
    env = {"PATH": "/usr/bin:/bin", "HOME": tempfile.gettempdir(), "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
           "POLARS_MAX_THREADS": "2", "PYTHONHASHSEED": "0"}
    try:
        r = subprocess.run([str(python), "-B", str(HARNESS), *map(str, files)], capture_output=True, text=True,
                           timeout=timeout, env=env, cwd=tempfile.gettempdir())
        lines, note = r.stdout.splitlines(), r.stderr.strip()[-300:] or f"exit code {r.returncode}"
    except subprocess.TimeoutExpired as e:
        lines, note = (e.stdout or b"").decode(errors="replace").splitlines(), "timeout"
    out = {}
    for line in lines:
        if line.startswith("KNOWNWRONG "):
            d = json.loads(line[len("KNOWNWRONG "):])
            out[d.pop("file")] = d
    if len(out) < len(files) and len(files) > 1:      # one file took the interpreter down: isolate the rest
        for f in files:
            if str(f) not in out:
                out.update(_run(python, [f], timeout))
    elif files and str(files[0]) not in out:
        out[str(files[0])] = {"verdict": "broken", "error": note, "cases": []}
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
                if error:
                    results = {str(a.path / "cases.py"): {"verdict": "noenv", "error": error, "cases": []} for a in group}
                else:
                    files = [(a.path / "cases.py").resolve() for a in group]
                    results = _run(box / "env" / "bin" / "python", files, 60 + 20 * len(files))
                for a in group:
                    res = results.get(str((a.path / "cases.py").resolve())) or results.get(str(a.path / "cases.py"))
                    res["python"] = res.get("python", rel.python)
                    if not keep_cases:
                        res.pop("cases", None)
                    out[a.id][rel.version] = res
            finally:
                shutil.rmtree(box, ignore_errors=True)
        done = {v: sum(1 for a in advisories if out[a.id].get(rel.version, {}).get("verdict") == v)
                for v in ("affected", "partial", "fixed", "imprecise", "missing", "broken", "noenv")}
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
        tested = {v: r for v, r in rel.items() if r["verdict"] in ("affected", "partial", "fixed")}
        bad = [v for v, r in rel.items() if r["verdict"] == "imprecise"]
        hit = [v for v, r in tested.items() if r["verdict"] != "fixed"]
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
