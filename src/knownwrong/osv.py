"""Export advisories in the OSV format, so that existing tools can read them:

    uv audit --service-url URL        pip-audit --vulnerability-service osv --osv-url URL/v1/query

These are correctness notices, not security advisories. The records say so in the text and carry
``database_specific.informational = "wrong-result"``, following the way RustSec marks unsound code.
"""
from __future__ import annotations

from datetime import date

from packaging.version import Version

from .model import RIGHT, WRONG, Advisory

NOTE = "Not a security issue: a released version returned a wrong value without an error. "


def _ranges(a: Advisory) -> list[dict]:
    """Turn per-release measurements into introduced/fixed events. Gaps in the measurement are not papered over:
    an interval ends at the first release that no longer returned a wrong value."""
    m = a.measured
    rel = sorted(((Version(v), v, r["verdict"]) for v, r in m["releases"].items()
                  if r["verdict"] in WRONG + RIGHT))
    events, inside, first = [], False, True
    for _, v, verdict in rel:
        if verdict in WRONG and not inside:
            events.append({"introduced": "0" if first and m.get("oldest_is_affected") else v})
            inside = True
        elif verdict in RIGHT and inside:
            events.append({"fixed": v})
            inside = False
        first = False
    return [{"type": "ECOSYSTEM", "events": events}]


def _stamp(d: date) -> str:
    return f"{d.isoformat()}T00:00:00Z"


def to_osv(a: Advisory, base_url: str, modified: date | None = None) -> dict:
    out = {
        "schema_version": "1.7.0",
        "id": a.id,
        "modified": _stamp(modified or a.fixed),
        "published": _stamp(a.fixed),
        "summary": a.title,
        "details": NOTE + "\n\n**When:** " + a.condition + "\n\n**Effect:** " + a.consequence
                   + (("\n\n**On an affected release:** " + a.workaround) if a.workaround else ""),
        "affected": [{
            "package": {"ecosystem": "PyPI", "name": a.package, "purl": f"pkg:pypi/{a.package}"},
            "ranges": _ranges(a),
            "versions": a.affected_versions(),
            "ecosystem_specific": {"symbols": list(a.symbols)},
        }],
        "references": [{"type": "ADVISORY", "url": f"{base_url}/{a.id}"}, {"type": "REPORT", "url": a.issue}]
                      + [{"type": "FIX", "url": u} for u in a.fixes]
                      + [{"type": "EVIDENCE", "url": f"{base_url}/{a.id}/cases.py"}],
        "database_specific": {
            "informational": "wrong-result",
            "kind": a.kind,
            "typical": a.typical,
            "verified": a.verified,
        },
    }
    if a.withdrawn:
        out["withdrawn"] = out["modified"] = a.withdrawn
        out["details"] = f"Withdrawn: {a.withdrawn_reason}\n\n" + out["details"]
    return out
