import random


def sample(rng: random.Random):
    outer = rng.choice(["large_list", "large_list", "nested_large_list", "list"])
    child = rng.choice(["large_string", "string", "string_view", "large_binary", "binary", "int64"])
    api = rng.choice(["Series", "from_arrow"])
    n = rng.randint(1, 3)

    budget = [9]

    def make_elem():
        if child == "int64":
            return rng.randint(-50, 50)
        choices = [s for s in ["a", "b", "cd", ""] if len(s) <= budget[0]]
        val = rng.choice(choices) if choices else ""
        budget[0] -= len(val)
        return val

    def make_list():
        if rng.random() < 0.15:
            return None
        return [make_elem() for _ in range(rng.randint(0, 2))]

    if outer == "nested_large_list":
        rows = [[make_list()] for _ in range(n)]
    else:
        rows = [make_list() for _ in range(n)]
    return {"rows": rows, "outer": outer, "child": child, "api": api}


def applies(p):
    if p["outer"] == "list":
        return False
    if p["child"] not in ("large_string", "string", "large_binary", "binary"):
        return False
    if p["outer"] == "nested_large_list":
        return any(r is not None and any(x is not None for x in r) for r in p["rows"])
    return any(r is not None for r in p["rows"])


def workaround(p):
    import polars as pl
    import pyarrow as pa

    def encode(val):
        if isinstance(val, str):
            return val.encode("ascii")
        if isinstance(val, list):
            return [encode(x) for x in val]
        return val

    def norm(val):
        if isinstance(val, (bytes, bytearray)):
            return list(val)
        if isinstance(val, list):
            return [norm(x) for x in val]
        return val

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
    rows = encode(p["rows"]) if "binary" in p["child"] else p["rows"]
    arr = pa.array(rows, type=dt)
    s = pl.from_arrow(pa.table({"c": arr})).to_series(0)
    return norm(s.to_list())
