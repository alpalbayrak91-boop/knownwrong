"""read_csv, read_table, and to_numeric truncate fields at an embedded NUL byte."""


def cases():
    return [
        ("c engine quoted int field with NUL suffix", True,
         {"csv": 'a\n1\n"1\x00xyz"\n3\n'}),
        ("c engine quoted bool field with NUL suffix", True,
         {"csv": 'a\nTrue\n"True\x00xyz"\nFalse\n'}),
        ("python engine float field with NUL suffix", True,
         {"csv": 'a\n1.5\n"1.5\x00xyz"\n3.5\n', "engine": "python"}),
        ("read_table c engine int field with NUL suffix", True,
         {"fn": "read_table", "csv": 'a\n2\n"2\x00123"\n4\n'}),
        ("to_numeric float string with NUL suffix", True,
         {"fn": "to_numeric", "vals": ["1.5", "2.5\x00xyz", "3.5"]}),
        ("c engine int field, no NUL", False,
         {"csv": "a\n1\n2\n3\n"}),
        ("python engine int field with NUL stays string", False,
         {"csv": 'a\n1\n"1\x00xyz"\n3\n', "engine": "python"}),
        ("to_numeric float strings, no NUL", False,
         {"fn": "to_numeric", "vals": ["1.5", "2.5", "3.5"]}),
    ]


def observed(p):
    import pandas as pd
    from io import StringIO

    fn = p.get("fn", "read_csv")
    if fn == "to_numeric":
        res = pd.to_numeric(pd.Series(p["vals"]), errors="coerce")
        return [str(v) for v in res.tolist()]
    kwargs = {}
    if "engine" in p:
        kwargs["engine"] = p["engine"]
    df = getattr(pd, fn)(StringIO(p["csv"]), **kwargs)
    return [str(v) for v in df["a"].tolist()]


def _parse_float_strict(s):
    if "\x00" in s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def expected(p):
    fn = p.get("fn", "read_csv")
    if fn == "to_numeric":
        vals = p["vals"]
        if all("\x00" not in v and v.lstrip("+-").isdigit() for v in vals):
            return [str(int(v)) for v in vals]
        out = []
        for v in vals:
            fv = _parse_float_strict(v)
            out.append("nan" if fv is None else str(fv))
        return out

    rows = p["csv"].splitlines()[1:]
    fields = [r[1:-1] if len(r) >= 2 and r[0] == '"' and r[-1] == '"' else r for r in rows]
    if any("\x00" in f for f in fields):
        return fields
    if all(f in ("True", "False") for f in fields):
        return fields
    try:
        return [str(int(f.strip())) for f in fields]
    except ValueError:
        pass
    try:
        return [str(float(f.strip())) for f in fields]
    except ValueError:
        return fields
