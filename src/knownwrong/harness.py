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
    fixed        every case is right
    raises       no case is wrong, but trigger cases raise an error instead of returning a value
    partial      only some trigger cases are wrong, near misses are right
    imprecise    a near miss is wrong: the documented condition is too narrow
    missing      the API does not exist in this release
    broken       the evidence itself failed

A rule file (``rule.py``, next to ``cases.py``) states the documented condition and the workaround as code, so that
they can be tested too, on many random inputs instead of a few chosen ones:

    sample(rng)          -> a random payload for observed() and expected(); rng is a random.Random
    applies(payload)     -> True if the documented condition holds, computed without the package
    workaround(payload)  -> optional; what the documented workaround returns, in the same form as observed()
"""
from __future__ import print_function

import importlib.util
import json
import math
import os
import random
import sys
import traceback
import warnings

REL_TOL = 1e-9
MISSING = (AttributeError, ImportError, NotImplementedError)
# Housekeeping notices do not tell the user that a value is wrong.
IGNORED = (DeprecationWarning, PendingDeprecationWarning, SyntaxWarning, ImportWarning, ResourceWarning)


def tells(category):
    """False for warnings about style, future removal or speed: they say nothing about the value."""
    return not issubclass(category, IGNORED) and category.__name__ != "PerformanceWarning"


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


def run_case(mod, payload, call=None):
    """Compare one call with the correct value. ``call`` defaults to observed()."""
    same = getattr(mod, "same", default_same)
    want = mod.expected(payload)
    if not is_plain(want):
        raise TypeError("expected() must return plain Python data, got " + type(want).__name__)
    call = call or mod.observed
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            got = call(payload)
        except MISSING as e:
            return {"outcome": "missing", "observed": type(e).__name__ + ": " + str(e)[:200]}
        except Exception as e:  # noqa: BLE001 - any error raised by the package is a loud failure, not a silent one
            return {"outcome": "raises", "observed": type(e).__name__ + ": " + str(e)[:200]}
    if not is_plain(got):
        raise TypeError(call.__name__ + "() must return plain Python data, got " + type(got).__name__)
    out = {"outcome": "right" if same(got, want) else "wrong", "observed": show(got), "expected": show(want)}
    notes = sorted({w.category.__name__ + ": " + str(w.message).strip().splitlines()[0][:160]
                    for w in caught if str(w.message).strip() and tells(w.category)})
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
    return "raises" if any(o == "raises" for o in trig) else "fixed"


def run_rule(cases_path, rule_path, n=400, seed=1, sampler_path=None, blind_path=None):
    """Test the documented condition and workaround on ``n`` different random payloads.

    ``condition`` counts the outcomes of the package separately for payloads that meet the condition and for the rest.
    On an affected release a perfect condition gives only "wrong" for the first and only "right" for the second; on a
    fixed release everything is right. ``workaround`` counts the outcomes of the workaround on payloads that meet it.
    ``sampler_path`` names a file whose sample() is used instead of the one in rule.py, so that a reviewer can attack the
    condition with other inputs than its author thought of. ``blind_path`` names a file with applies() and workaround()
    written strictly from the advisory text alone, without seeing rule.py, to verify text-code equivalence.
    """
    try:
        mod, rule = load(cases_path), load(rule_path)
        draw = (load(sampler_path) if sampler_path else rule).sample
        blind = load(blind_path) if blind_path else None
        rng, seen = random.Random(seed), set()
        count = {"applies": {}, "other": {}}
        around, odd = {}, []
        blind_dis = {"rule_only": 0, "blind_only": 0}
        blind_around, blind_odd = {}, []
        with_right, with_wrong = set(), []                 # warnings, by category
        for _ in range(20 * n):
            if len(seen) >= n:
                break
            payload = draw(rng)
            if not is_plain(payload):
                raise TypeError("sample() must return plain Python data")
            key = repr(payload)
            if key in seen:
                continue
            seen.add(key)
            r_applies = bool(rule.applies(payload))
            group = "applies" if r_applies else "other"
            r = run_case(mod, payload)
            count[group][r["outcome"]] = count[group].get(r["outcome"], 0) + 1
            kinds = {w.split(":")[0] for w in r.get("warnings", ())}
            if r["outcome"] == "wrong":
                with_wrong.append(kinds)
            elif r["outcome"] == "right":
                with_right |= kinds
            if r["outcome"] != ("wrong" if r_applies else "right") and len(odd) < 6:
                odd.append(dict(r, payload=show(payload), applies=r_applies))
            if r_applies and hasattr(rule, "workaround"):
                w = run_case(mod, payload, rule.workaround)
                around[w["outcome"]] = around.get(w["outcome"], 0) + 1
                if w["outcome"] != "right" and sum("workaround" in o for o in odd) < 3:
                    odd.append(dict(w, payload=show(payload), workaround=True))
            if blind is not None:
                b_applies = bool(blind.applies(payload))
                if r_applies and not b_applies:
                    blind_dis["rule_only"] += 1
                    if len(blind_odd) < 6:
                        blind_odd.append(dict(r, payload=show(payload), rule_applies=True, blind_applies=False))
                elif b_applies and not r_applies:
                    blind_dis["blind_only"] += 1
                    if len(blind_odd) < 6:
                        blind_odd.append(dict(r, payload=show(payload), rule_applies=False, blind_applies=True))
                if (r_applies or b_applies) and hasattr(blind, "workaround"):
                    bw = run_case(mod, payload, blind.workaround)
                    blind_around[bw["outcome"]] = blind_around.get(bw["outcome"], 0) + 1
                    if bw["outcome"] != "right" and sum("blind_workaround" in o for o in blind_odd) < 3:
                        blind_odd.append(dict(bw, payload=show(payload), blind_workaround=True))
        # A warning that also comes with right results does not tell the user that this one is wrong.
        silent = sum(not kinds - with_right for kinds in with_wrong)
        res = {"tested": len(seen), "seed": seed, "condition": count, "workaround": around, "wrong_without_warning": silent,
               "unexpected": odd}
        if blind is not None:
            res["blind"] = {"tested": len(seen), "disagree": blind_dis, "workaround": blind_around, "mismatches": blind_odd}
        return res
    except BaseException as e:  # noqa: BLE001 - report, never hide
        if isinstance(e, KeyboardInterrupt):
            raise
        return {"tested": 0, "error": "".join(traceback.format_exception(type(e), e, e.__traceback__)).strip()[-900:]}


def run_variants(path):
    """Results of variants() -> [(label, call)], to compare two releases. No statement about which one is right."""
    out = []
    try:
        for label, call in load(path).variants():
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                try:
                    got = call()
                    got = got if is_plain(got) else "NOT PLAIN DATA: " + type(got).__name__
                except Exception as e:  # noqa: BLE001
                    got = "raises " + type(e).__name__ + ": " + str(e)[:160]
            loud = sorted({w.category.__name__ for w in caught if tells(w.category)})
            out.append({"label": label, "result": show(got, 3000), "warnings": loud})
    except BaseException as e:  # noqa: BLE001
        if isinstance(e, KeyboardInterrupt):
            raise
        return {"variants": out, "error": "".join(traceback.format_exception(type(e), e, e.__traceback__)).strip()[-900:]}
    return {"variants": out}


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
    """python harness.py cases.py [cases.py ...]         -> one JSON line per file
    python harness.py --rule cases.py rule.py N SEED [other_sampler.py] [blind_rule.py]  -> one JSON line
    python harness.py --variants variants.py          -> one JSON line"""
    if argv[:1] == ["--variants"]:
        sys.stdout.write("KNOWNWRONG " + json.dumps(run_variants(argv[1])) + "\n")
        return 0
    if argv[:1] == ["--rule"]:
        sampler = argv[5] if len(argv) > 5 and argv[5] else None
        blind = argv[6] if len(argv) > 6 and argv[6] else None
        res = run_rule(argv[1], argv[2], int(argv[3]), int(argv[4]), sampler, blind)
        res["python"] = "%d.%d.%d" % sys.version_info[:3]
        sys.stdout.write("KNOWNWRONG " + json.dumps(res, sort_keys=True) + "\n")
        return 0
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
