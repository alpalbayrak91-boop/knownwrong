import random


def sample(rng: random.Random):
    api = rng.choice(["expr", "expr", "series", "column"])
    prefix_pool = ["", "P", "ab", "abc", "abcd", "abcde", "\u00e9", "\u00e9\u00e9", "\u4e2d", "\U0001f600"]
    prefix = rng.choice(prefix_pool)
    n = rng.choice([0, 1, 2, 3, 4])
    values = []
    prefixes = []
    for _ in range(n):
        if rng.random() < 0.12:
            values.append(None)
            prefixes.append(prefix)
            continue
        pref = rng.choice(prefix_pool) if api == "column" else prefix
        prefixes.append(pref)
        base = pref if rng.random() < 0.7 else "X"
        pad_char = rng.choice(["x", "\u00e9"])
        pad_bytes = len(pad_char.encode("utf-8"))
        target = rng.choice([4, 11, 12, 13, 14, 20])
        need = max(0, target - len(base.encode("utf-8")))
        values.append(base + pad_char * (need // pad_bytes))
    if api == "column":
        return {"api": "column", "values": values, "prefixes": prefixes}
    return {"api": api, "values": values, "prefix": prefix}


def applies(p):
    if p.get("api") == "column" and len(p["prefixes"]) != 1:
        return False
    pairs = (
        zip(p["values"], p["prefixes"])
        if p.get("api") == "column"
        else ((s, p["prefix"]) for s in p["values"])
    )
    return any(
        s is not None
        and pref is not None
        and s.startswith(pref)
        and len(s.encode("utf-8")) > 12
        and len(pref.encode("utf-8")) < 4
        for s, pref in pairs
    )


def workaround(p):
    import polars as pl

    api = p.get("api", "expr")
    if api == "series":
        s = pl.Series("a", p["values"], dtype=pl.String)
        pref = p["prefix"]
        return (s.str.slice(0, len(pref)) == pref).to_list()
    if api == "column":
        df = pl.DataFrame({"a": p["values"], "p": p["prefixes"]}, schema={"a": pl.String, "p": pl.String})
        return df.select(pl.col("a").str.slice(0, pl.col("p").str.len_chars()) == pl.col("p"))["a"].to_list()
    df = pl.DataFrame({"a": p["values"]}, schema={"a": pl.String})
    pref = p["prefix"]
    return df.select(pl.col("a").str.slice(0, len(pref)) == pref)["a"].to_list()
