import random


def sample(rng: random.Random):
    mode = rng.choice(["direct", "direct", "join"])
    n = rng.randint(1, 5)
    a_kind = rng.choice(["int", "float"])
    fb_kind = rng.choice(["int", "float", "str"])
    first = rng.choice(["a", "a", "repr"])

    if a_kind == "int":
        a = [rng.randint(-4, 6) for _ in range(n)]
    else:
        base = [-2.5, -0.5, 0.0, 1.25, 3.5, 7.75]
        a = [rng.choice(base) for _ in range(n)]

    words = ["Zero", "One", "Two", "Alpha", "Beta", ""]
    if rng.random() < 0.4:
        rep = [None if rng.random() < 0.4 else rng.choice(words) for _ in range(n)]
        if all(x is None for x in rep):
            rep[0] = rng.choice(words)
    else:
        rep = [rng.choice(words) for _ in range(n)]

    if fb_kind == "int":
        fallback = [rng.randint(-5, 20) for _ in range(n)]
    elif fb_kind == "float":
        fb_pool = [-4.25, -1.5, 0.5, 2.25, 9.5, 14.75]
        fallback = [rng.choice(fb_pool) for _ in range(n)]
    else:
        fallback = [str(rng.randint(0, 99)) for _ in range(n)]

    p = {
        "mode": mode,
        "a": a,
        "repr": rep,
        "fallback": fallback,
        "first": first,
        "fb_kind": fb_kind,
    }
    if rng.random() < 0.25:
        p["literal_fb"] = True
    if mode == "direct" and rng.random() < 0.25:
        p["eager"] = True
    return p


def applies(p):
    return p["first"] == "a" and p["fb_kind"] != "str"


def workaround(p):
    import polars as pl

    cols = [p["first"], "repr" if p["first"] == "a" else "a"]
    fb_expr = str(p["fallback"][0]) if p.get("literal_fb") else pl.col("fb").cast(pl.Utf8)
    if p["mode"] == "join":
        table = pl.LazyFrame({"a": p["a"]})
        decoding = (
            pl.LazyFrame({"a": p["a"], "repr": p["repr"]})
            .select("a", pl.concat_str(cols, separator=" - ").alias("a_repr"))
        )
        fallback = pl.LazyFrame({"a": p["a"], "fb": p["fallback"]})
        out = (
            table
            .join(decoding, on="a")
            .join(fallback, on="a")
            .select(pl.col("a_repr").fill_null(fb_expr).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    lf = pl.LazyFrame({"a": p["a"], "repr": p["repr"], "fb": p["fallback"]})
    if p.get("eager"):
        out = lf.collect().select(pl.concat_str(cols, separator=" - ").fill_null(fb_expr).alias("out"))
    else:
        out = lf.select(pl.concat_str(cols, separator=" - ").fill_null(fb_expr).alias("out")).collect()
    return sorted(out["out"].to_list(), key=str)
