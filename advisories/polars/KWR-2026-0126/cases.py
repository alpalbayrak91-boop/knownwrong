"""polars.Series and pl.from_arrow corrupt string/binary children in Arrow large_list arrays."""


def cases():
    return [
        ("large_list<large_string> via Series", True,
         {"rows": [["a"], ["bc"]], "outer": "large_list", "child": "large_string", "api": "Series"}),
        ("large_list<string> via from_arrow", True,
         {"rows": [["a", "b"], ["cd"]], "outer": "large_list", "child": "string", "api": "from_arrow"}),
        ("large_list<large_binary> via Series", True,
         {"rows": [["a"], ["bc"]], "outer": "large_list", "child": "large_binary", "api": "Series"}),
        ("nested large_list<large_list<large_string>>", True,
         {"rows": [[["a"]], [["bc"]]], "outer": "nested_large_list", "child": "large_string", "api": "Series"}),
        ("32-bit list<large_string>", False,
         {"rows": [["a"], ["bc"]], "outer": "list", "child": "large_string", "api": "Series"}),
        ("large_list<string_view>", False,
         {"rows": [["a"], ["bc"]], "outer": "large_list", "child": "string_view", "api": "Series"}),
        ("large_list<int64>", False,
         {"rows": [[1], [2]], "outer": "large_list", "child": "int64", "api": "Series"}),
    ]


def _encode(val):
    if isinstance(val, str):
        return val.encode("ascii")
    if isinstance(val, list):
        return [_encode(x) for x in val]
    return val


def _make_arrow(p):
    import pyarrow as pa

    child_map = {
        "large_string": pa.large_string(),
        "string": pa.string(),
        "string_view": pa.string_view(),
        "large_binary": pa.large_binary(),
        "binary": pa.binary(),
        "int64": pa.int64(),
    }
    ct = child_map[p["child"]]
    if p["outer"] == "list":
        dt = pa.list_(ct)
    elif p["outer"] == "nested_large_list":
        dt = pa.large_list(pa.large_list(ct))
    else:
        dt = pa.large_list(ct)
    rows = _encode(p["rows"]) if "binary" in p["child"] else p["rows"]
    return pa.array(rows, type=dt)


def _norm(val):
    if isinstance(val, (bytes, bytearray)):
        return list(val)
    if isinstance(val, list):
        return [_norm(x) for x in val]
    return val


def observed(p):
    import polars as pl

    arr = _make_arrow(p)
    s = pl.from_arrow(arr) if p["api"] == "from_arrow" else pl.Series("c", arr)
    return _norm(s.to_list())


def expected(p):
    rows = _encode(p["rows"]) if "binary" in p["child"] else p["rows"]
    return _norm(rows)
