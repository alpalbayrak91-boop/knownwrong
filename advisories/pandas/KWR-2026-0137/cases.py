"""pandas.read_json rounds large integer strings through float64 during dtype inference."""


def _build_json(p):
    vals = p["values"]
    quoted = p.get("quoted", True)
    fmt = (lambda v: '"%s"' % v) if quoted else (lambda v: str(v))
    typ = p.get("typ", "frame")
    orient = p.get("orient", "columns")
    lines = p.get("lines", False)
    if lines:
        return "\n".join('{"tid": %s}' % fmt(v) for v in vals)
    if typ == "series":
        if orient == "values":
            return "[%s]" % ", ".join(fmt(v) for v in vals)
        return "{%s}" % ", ".join('"%d": %s' % (i, fmt(v)) for i, v in enumerate(vals))
    if orient == "records":
        return "[%s]" % ", ".join('{"tid": %s}' % fmt(v) for v in vals)
    if orient == "index":
        return "{%s}" % ", ".join('"%d": {"tid": %s}' % (i, fmt(v)) for i, v in enumerate(vals))
    if orient == "values":
        return "[%s]" % ", ".join("[%s]" % fmt(v) for v in vals)
    if orient == "split":
        data = ", ".join("[%s]" % fmt(v) for v in vals)
        idx = ", ".join(str(i) for i in range(len(vals)))
        return '{"columns": ["tid"], "index": [%s], "data": [%s]}' % (idx, data)
    return '{"tid": [%s]}' % ", ".join(fmt(v) for v in vals)


def cases():
    return [
        ("frame columns, positive 16-digit string", True, {
            "typ": "frame", "orient": "columns", "lines": False, "quoted": True, "dtype": True,
            "values": ["9999999999999999"],
        }),
        ("frame records, negative int above 2**53", True, {
            "typ": "frame", "orient": "records", "lines": False, "quoted": True, "dtype": True,
            "values": ["-9007199254740993", "42"],
        }),
        ("frame index, positive 16-digit string", True, {
            "typ": "frame", "orient": "index", "lines": False, "quoted": True, "dtype": True,
            "values": ["9999999999999999", "7"],
        }),
        ("series values, convert_dates=False, mixed strings", True, {
            "typ": "series", "orient": "values", "lines": False, "quoted": True, "dtype": True,
            "values": ["9999999999999998", "9999999999999999", "10000000000000001"],
        }),
        ("frame lines=True, 2**63 - 1 string", True, {
            "typ": "frame", "orient": "records", "lines": True, "quoted": True, "dtype": True,
            "values": ["9223372036854775807", "1"],
        }),
        ("float64-exact 17-digit string", False, {
            "typ": "frame", "orient": "columns", "lines": False, "quoted": True, "dtype": True,
            "values": ["10000000000000000"],
        }),
        ("unquoted JSON integer above 2**53", False, {
            "typ": "frame", "orient": "columns", "lines": False, "quoted": False, "dtype": True,
            "values": ["9999999999999999"],
        }),
        ("explicit dtype='int64'", False, {
            "typ": "frame", "orient": "columns", "lines": False, "quoted": True, "dtype": "int64",
            "values": ["9999999999999999"],
        }),
        ("small integer strings", False, {
            "typ": "frame", "orient": "columns", "lines": False, "quoted": True, "dtype": True,
            "values": ["1", "-42", "9007199254740992"],
        }),
    ]


def observed(p):
    import io
    import pandas as pd

    text = _build_json(p)
    typ = p.get("typ", "frame")
    orient = p.get("orient", "columns")
    lines = p.get("lines", False)
    dtype = p.get("dtype", True)
    kw = {"typ": typ, "lines": lines, "dtype": dtype}
    if not lines:
        kw["orient"] = orient
    if typ == "series":
        kw["convert_dates"] = False
    res = pd.read_json(io.StringIO(text), **kw)
    if isinstance(res, pd.DataFrame):
        col = res.iloc[:, 0]
        return [int(v) for v in col.tolist()]
    return [int(v) for v in res.tolist()]


def expected(p):
    # JSON decimal integer strings denote exact integers; parsing them must preserve int(v).
    return [int(v) for v in p["values"]]
