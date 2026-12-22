"""pandas.read_csv (c engine) truncates integer and boolean fields at an embedded NUL byte."""


def cases():
    return [
        ("quoted int field with NUL suffix", True, {"csv": "a\n1\n\"1\x00xyz\"\n3\n"}),
        ("quoted bool field with NUL suffix", True, {"csv": "a\nTrue\n\"True\x00xyz\"\nFalse\n"}),
        ("quoted int field, NUL then digits", True, {"csv": "a\n2\n\"2\x00123\"\n4\n"}),
        ("int field, no NUL", False, {"csv": "a\n1\n2\n3\n"}),
        ("bool field, no NUL", False, {"csv": "a\nTrue\nFalse\nTrue\n"}),
        ("quoted int field, trailing spaces only", False, {"csv": "a\n1\n\" 2 \"\n3\n"}),
    ]


def observed(p):
    import pandas as pd
    from io import StringIO
    df = pd.read_csv(StringIO(p["csv"]))
    return [str(v) for v in df["a"].tolist()]


def expected(p):
    # A field is a single CSV value; the c engine must not accept a value whose
    # trailing bytes after an embedded NUL are discarded. Fields that are not a
    # valid integer / boolean literal are therefore kept as strings, exactly as
    # engine="python" does (documented: the python engine leaves unparseable
    # values as strings). Only the NUL-bearing cases are affected; the near
    # misses are ordinary literals that convert normally.
    rows = p["csv"].splitlines()[1:]
    out = []
    for row in rows:
        field = row.strip('"')
        if "\x00" in field:
            out.append(field)          # not a valid literal -> stays a string
        elif field in ("True", "False"):
            out.append(field)
        else:
            out.append(str(int(field)))
    return out
