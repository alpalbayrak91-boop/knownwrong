"""pandas 1.5.0-1.5.1: monotonic Index/MultiIndex joins collapse duplicate matches on nullable extension dtypes."""


def cases():
    return [
        ("df.join string MultiIndex inner, left dup", True,
         {"fn": "df.join", "how": "inner", "dtype": "string",
          "left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]], "right": [["a1", "c1"]]}),
        ("df.join Int64 MultiIndex right, left dup", True,
         {"fn": "df.join", "how": "right", "dtype": "Int64",
          "left": [[1, 1], [1, 2], [2, 3]], "right": [[1, 3]]}),
        ("idx.join string inner, left dup", True,
         {"fn": "idx.join", "how": "inner", "dtype": "string",
          "left": ["a1", "a1", "a2"], "right": ["a1"]}),
        ("idx.join Int64 left, right dup", True,
         {"fn": "idx.join", "how": "left", "dtype": "Int64",
          "left": [1, 2], "right": [1, 1]}),
        ("mi.join Float64 inner, left dup", True,
         {"fn": "mi.join", "how": "inner", "dtype": "Float64",
          "left": [[1.0, 1.0], [1.0, 2.0], [2.0, 3.0]], "right": [[1.0, 3.0]]}),
        ("df.join object MultiIndex inner, left dup", False,
         {"fn": "df.join", "how": "inner", "dtype": "object",
          "left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]], "right": [["a1", "c1"]]}),
        ("df.join string MultiIndex inner, single match", False,
         {"fn": "df.join", "how": "inner", "dtype": "string",
          "left": [["a1", "b1"], ["a2", "b2"]], "right": [["a1", "c1"]]}),
        ("df.join string MultiIndex left, left dup", False,
         {"fn": "df.join", "how": "left", "dtype": "string",
          "left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]], "right": [["a1", "c1"]]}),
        ("df.join string MultiIndex inner, both dup", False,
         {"fn": "df.join", "how": "inner", "dtype": "string",
          "left": [["a1", "b1"], ["a1", "b2"]], "right": [["a1", "c1"], ["a1", "c2"]]}),
        ("df.join string MultiIndex inner, non-monotonic left", False,
         {"fn": "df.join", "how": "inner", "dtype": "string",
          "left": [["a2", "b3"], ["a1", "b1"], ["a1", "b2"]], "right": [["a1", "c1"]]}),
    ]


def _make_dtype(pd, name):
    return pd.StringDtype() if name == "string" else name


def observed(p):
    import pandas as pd

    dt = _make_dtype(pd, p["dtype"])
    fn = p["fn"]
    how = p["how"]
    if fn == "idx.join":
        x = pd.Index(p["left"], dtype=dt)
        y = pd.Index(p["right"], dtype=dt)
        return len(x.join(y, how=how))
    if fn == "mi.join":
        x = pd.MultiIndex.from_arrays(
            [pd.Series([r[0] for r in p["left"]], dtype=dt),
             pd.Series([r[1] for r in p["left"]], dtype=dt)],
            names=["a", "b"],
        )
        y = pd.MultiIndex.from_arrays(
            [pd.Series([r[0] for r in p["right"]], dtype=dt),
             pd.Series([r[1] for r in p["right"]], dtype=dt)],
            names=["a", "c"],
        )
        return len(x.join(y, how=how))
    x = pd.DataFrame(
        {"a": [r[0] for r in p["left"]], "b": [r[1] for r in p["left"]]}, dtype=dt
    ).set_index(["a", "b"])
    y = pd.DataFrame(
        {"a": [r[0] for r in p["right"]], "c": [r[1] for r in p["right"]]}, dtype=dt
    ).set_index(["a", "c"])
    if fn == "merge":
        return len(pd.merge(x, y, left_index=True, right_index=True, how=how))
    # Count rows only; materializing tuples from affected MultiIndex joins raises ValueError.
    return len(x.join(y, how=how))


def expected(p):
    if p["fn"] == "idx.join":
        lk = list(p["left"])
        rk = list(p["right"])
    else:
        lk = [r[0] for r in p["left"]]
        rk = [r[0] for r in p["right"]]
    how = p["how"]
    rc = {}
    for k in rk:
        rc[k] = rc.get(k, 0) + 1
    lc = {}
    for k in lk:
        lc[k] = lc.get(k, 0) + 1
    if how == "inner":
        return sum(rc.get(k, 0) for k in lk)
    if how == "left":
        return sum(max(1, rc.get(k, 0)) for k in lk)
    if how == "right":
        return sum(max(1, lc.get(k, 0)) for k in rk)
    # outer
    keys = set(lk) | set(rk)
    return sum(max(1, lc.get(k, 0)) * max(1, rc.get(k, 0)) for k in keys)
