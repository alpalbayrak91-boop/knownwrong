"""Counts about the database itself, and samples for a human audit. Every number we state in public comes from here."""
from __future__ import annotations

import csv
import random
from collections import Counter
from pathlib import Path

from .model import RIGHT, WRONG, Advisory

TESTED = (*WRONG, *RIGHT, "imprecise", "missing")     # the evidence gave an answer on this release


def stats(advisories: list[Advisory]) -> dict:
    live = [a for a in advisories if not a.withdrawn]
    verified = [a for a in live if a.verified]
    measured = [(a, a.measured) for a in live if a.measured]
    runs = Counter(r["verdict"] for _, m in measured for r in m["releases"].values())
    return {
        "advisories": len(live),
        "verified": len(verified),
        "unverified": len(live) - len(verified),
        "withdrawn": len(advisories) - len(live),
        "by_package": dict(Counter(a.package for a in live).most_common()),
        "verified_by_package": dict(Counter(a.package for a in verified).most_common()),
        "measured": len(measured),
        "releases_tested": len({(a.package, v) for a, m in measured for v, r in m["releases"].items()
                                if r["verdict"] in TESTED}),
        "evidence_runs": sum(runs[v] for v in TESTED),
        "open_points": {
            "the condition has not been tested on random inputs": sum(not (a.path / "rule.py").exists() for a in live),
            "that test was run and found a problem": sum((a.path / "rule.py").exists() and bool(a.open_problems) for a in live),
            "newer releases raise an error instead of returning the right value": sum(a.fix == "error" for a, _ in measured),
            "no release contains the fix yet": sum(not m["first_fixed"] for _, m in measured),
            "a near miss is wrong on some release": sum(any(r["verdict"] == "imprecise" for r in m["releases"].values())
                                                        for _, m in measured),
            "only some trigger cases are wrong on some release": sum(
                any(r["verdict"] == "partial" for r in m["releases"].values()) for _, m in measured),
            "the affected release prints a warning": sum(any(c.get("warnings") for c in m["example"] if c["trigger"])
                                                         for _, m in measured),
            "no function named, so the checker cannot match it": sum(not a.symbols for a in live),
        },
    }


def audits(folder: Path) -> tuple[dict[str, dict[str, int]], dict]:
    """Verdict counts per audit, and how often the audits agree on entries that more than one of them saw."""
    seen: dict[str, dict[str, str]] = {}
    for f in sorted(x for x in folder.glob("*.csv") if not x.stem.endswith("-sample")):
        with f.open(newline="") as h:
            seen[f.stem] = {r["id"]: r["verdict"] for r in csv.DictReader(h)}
    counts = {name: dict(sorted(Counter(v.values()).items())) for name, v in seen.items()}
    shared = {i: [v[i] for v in seen.values() if i in v] for v in seen.values() for i in v}
    shared = {i: v for i, v in shared.items() if len(v) > 1}
    return counts, {"entries": len(shared), "same_verdict": sum(len(set(v)) == 1 for v in shared.values())}


def sample(advisories: list[Advisory], n: int, seed: int, include_unverified: bool = False) -> list[Advisory]:
    """A random sample that anyone can draw again from the same commit with the same seed."""
    live = sorted((a for a in advisories if not a.withdrawn), key=lambda a: a.id)
    pool = [a for a in live if a.verified] if (not include_unverified and any(a.verified for a in live)) else live
    return sorted(random.Random(seed).sample(pool, min(n, len(pool))), key=lambda a: a.id)
