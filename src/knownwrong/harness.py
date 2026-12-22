"""Run the executable evidence of one or more advisories against the packages installed right now.

This file is deliberately self-contained: standard library only, Python 3.8 syntax, no import of the
rest of the project. It is copied next to old releases of scientific packages and executed there.

An evidence file (``cases.py``) defines:

    cases()            -> list of (name, trigger, payload); payload is plain Python data
    observed(payload)  -> what the released package returns, converted to plain Python data
    expected(payload)  -> the correct value, computed without the package under test
    same(a, b)         -> optional; default is ``default_same`` below

``trigger`` is True when the documented condition holds, so the package must be wrong on affected
releases. It is False for near misses: similar calls that must be right on every release. Together
they test the condition from both sides.

Outcome of a case: "right", "wrong", "raises" (the call raised) or "missing" (the API does not exist).
Outcome of a release:

    affected     every trigger case is wrong, every near miss is right
    fixed        every case is right, or trigger cases raise instead of returning a wrong value
    partial      only some trigger cases are wrong, near misses are right
    imprecise    a near miss is wrong: the documented condition is too narrow
    missing      the API does not exist in this release
    broken       the evidence itself failed
"""
from __future__ import print_function

import importlib.util
import json
import math
import os
import sys
import traceback
import warnings

REL_TOL = 1e-9
MISSING = (AttributeError, ImportError, NotImplementedError)
# Housekeeping notices do not tell the user that a value is wrong.
IGNORED = (DeprecationWarning, PendingDeprecationWarning, SyntaxWarning, ImportWarning, ResourceWarning)


def default_same(a, b):
    """Equality for plain data. NaN equals NaN; floats agree within a relative tolerance."""
    if isinstance(a, bool) or isinstance(b, bool):
        return isinstance(a, bool) and isinstance(b, bool) and a == b
    if isinstance(a, complex) or isinstance(b, complex):
        try:
            a, b = complex(a), complex(b)
        except (TypeError, ValueError):
            return False
        return default_same(a.real, b.real) and default_same(a.imag, b.imag)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        if isinstance(a, int) and isinstance(b, int):
            return a == b
        if math.isnan(a) or math.isnan(b):
            return math.isnan(a) and math.isnan(b)
        if math.isinf(a) or math.isinf(b):
            return a == b
        return math.isclose(a, b, rel_tol=REL_TOL, abs_tol=1e-300)
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(default_same(x, y) for x, y in zip(a, b))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(default_same(a[k], b[k]) for k in a)
    return type(a) is type(b) and a == b


def is_plain(x, depth=0):
    if x is None or isinstance(x, (bool, int, float, complex, str)):
        # numpy scalars subclass float/complex/str: insist on the builtin type
        return type(x) in (type(None), bool, int, float, complex, str)
    if depth > 12:
        return False
    if type(x) in (list, tuple):
        return all(is_plain(y, depth + 1) for y in x)
    if type(x) is dict:
        return all(is_plain(k, depth + 1) and is_plain(v, depth + 1) for k, v in x.items())
    return False


def show(x, limit=400):
    s = repr(x)
    return s if len(s) <= limit else s[:limit] + "..."


def load(path):
    spec = importlib.util.spec_from_file_location("evidence_" + str(abs(hash(path))), path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def run_case(mod, payload):
    same = getattr(mod, "same", default_same)
    want = mod.expected(payload)
    if not is_plain(want):
        raise TypeError("expected() must return plain Python data, got " + type(want).__name__)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            got = mod.observed(payload)
        except MISSING as e:
            return {"outcome": "missing", "observed": type(e).__name__ + ": " + str(e)[:200]}
        except Exception as e:  # noqa: BLE001 - any error raised by the package is a loud failure, not a silent one
            return {"outcome": "raises", "observed": type(e).__name__ + ": " + str(e)[:200]}
    if not is_plain(got):
        raise TypeError("observed() must return plain Python data, got " + type(got).__name__)
    out = {"outcome": "right" if same(got, want) else "wrong", "observed": show(got), "expected": show(want)}
    notes = sorted({w.category.__name__ + ": " + str(w.message).strip().splitlines()[0][:160]
                    for w in caught if str(w.message).strip() and not issubclass(w.category, IGNORED)})
    if notes:
        out["warnings"] = notes[:5]
    return out


def verdict(results):
    trig = [r["outcome"] for r in results if r["trigger"]]
    near = [r["outcome"] for r in results if not r["trigger"]]
    if not trig or not near:
        return "broken"
    if all(o == "missing" for o in trig):
        return "missing"
    if any(o == "wrong" for o in near):
        return "imprecise"
    if any(o != "right" for o in near):
        return "missing" if any(o == "missing" for o in near) else "broken"
    if all(o == "wrong" for o in trig):
        return "affected"
    if any(o == "wrong" for o in trig):
        return "partial"
    return "fixed"


def run(path):
    try:
        mod = load(path)
        results = []
        for name, trigger, payload in mod.cases():
            if not is_plain(payload):
                raise TypeError("payload of case %r is not plain Python data" % (name,))
            r = run_case(mod, payload)
            r.update(name=name, trigger=bool(trigger))
            results.append(r)
        return {"verdict": verdict(results), "cases": results}
    except BaseException as e:  # noqa: BLE001 - report, never hide
        if isinstance(e, KeyboardInterrupt):
            raise
        return {"verdict": "broken", "error": "".join(traceback.format_exception_only(type(e), e)).strip()[:600],
                "cases": []}


def main(argv):
    """python harness.py cases.py [cases.py ...]  -> one JSON line per file"""
    for path in argv:
        res = run(path)
        res["file"] = path
        res["python"] = "%d.%d.%d" % sys.version_info[:3]
        sys.stdout.write("KNOWNWRONG " + json.dumps(res, sort_keys=True) + "\n")
        sys.stdout.flush()
    return 0


if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main(sys.argv[1:]))
