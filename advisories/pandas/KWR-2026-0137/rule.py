import random


def sample(rng: random.Random):
    typ = rng.choice(["frame", "frame", "frame", "series"])
    if typ == "series":
        orient = rng.choice(["values", "index"])
        lines = False
    else:
        lines = rng.random() < 0.2
        orient = "records" if lines else rng.choice(["columns", "records", "index", "values", "split"])
    quoted = rng.random() < 0.8
    dtype = rng.choice([True, True, True, "int64", False])
    n = rng.randint(1, 5)
    values = []
    for _ in range(n):
        kind = rng.choice(["small", "exact_big", "inexact_pos", "inexact_neg", "extreme"])
        if kind == "small":
            v = rng.randint(-10**9, 10**9)
        elif kind == "exact_big":
            v = rng.choice([2**53, -(2**53), 10**16, 9999999999999998, -(2**63)])
        elif kind == "inexact_pos":
            v = 2**53 + rng.randrange(1, 10000, 2)
        elif kind == "inexact_neg":
            v = -(2**53 + rng.randrange(1, 10000, 2))
        else:
            v = rng.choice([9999999999999999, 10000000000000001, 2**63 - 1, -(2**63) + 1])
        values.append(str(v))
    return {
        "typ": typ,
        "orient": orient,
        "lines": lines,
        "quoted": quoted,
        "dtype": dtype,
        "values": values,
    }


def applies(p):
    if not p.get("quoted", True):
        return False
    if p.get("dtype", True) is not True:
        return False
    return any(int(float(int(v))) != int(v) for v in p["values"])


def workaround(p):
    import io
    import pandas as pd

    vals = p["values"]
    quoted = p.get("quoted", True)
    fmt = (lambda v: '"%s"' % v) if quoted else (lambda v: str(v))
    typ = p.get("typ", "frame")
    orient = p.get("orient", "columns")
    lines = p.get("lines", False)
    if lines:
        text = "\n".join('{"tid": %s}' % fmt(v) for v in vals)
    elif typ == "series":
        if orient == "values":
            text = "[%s]" % ", ".join(fmt(v) for v in vals)
        else:
            text = "{%s}" % ", ".join('"%d": %s' % (i, fmt(v)) for i, v in enumerate(vals))
    elif orient == "records":
        text = "[%s]" % ", ".join('{"tid": %s}' % fmt(v) for v in vals)
    elif orient == "index":
        text = "{%s}" % ", ".join('"%d": {"tid": %s}' % (i, fmt(v)) for i, v in enumerate(vals))
    elif orient == "values":
        text = "[%s]" % ", ".join("[%s]" % fmt(v) for v in vals)
    elif orient == "split":
        data = ", ".join("[%s]" % fmt(v) for v in vals)
        idx = ", ".join(str(i) for i in range(len(vals)))
        text = '{"columns": ["tid"], "index": [%s], "data": [%s]}' % (idx, data)
    else:
        text = '{"tid": [%s]}' % ", ".join(fmt(v) for v in vals)

    kw = {"typ": typ, "lines": lines, "dtype": "int64"}
    if not lines:
        kw["orient"] = orient
    if typ == "series":
        kw["convert_dates"] = False
    res = pd.read_json(io.StringIO(text), **kw)
    if isinstance(res, pd.DataFrame):
        return [int(v) for v in res.iloc[:, 0].tolist()]
    return [int(v) for v in res.tolist()]
