import random


def sample(rng: random.Random):
    mode = rng.choice(["direct", "join", "vertical"])
    n = rng.randint(1, 3)
    if mode == "vertical":
        n = rng.randint(2, 3)
        a = [rng.randint(1, 9) for _ in range(n)]
        repr_vals = ["x"] * n
        first = "a"
    else:
        a_is_float = rng.random() < 0.3
        a = [i + 0.5 for i in range(n)] if a_is_float else [i for i in range(n)]
        words = ["Zero", "One", "Two", "Three", "Four"]
        repr_vals = [words[i] for i in range(n)]
        first = rng.choice(["a", "a", "repr"])
    fb_kind = rng.choice(["int", "float", "str"])
    if fb_kind == "int":
        fb = [rng.randint(0, 9) for _ in range(n)]
    elif fb_kind == "float":
        fb = [round(rng.uniform(0.5, 9.5), 1) for _ in range(n)]
    else:
        fb = [str(rng.randint(0, 9)) for _ in range(n)]
    return {
        "mode": mode,
        "a": a,
        "repr": repr_vals,
        "fallback": fb,
        "first": first,
        "fb_kind": fb_kind,
    }


def applies(p):
    return p["first"] == "a" and p["fb_kind"] != "str"


def workaround(p):
    import polars as pl

    cols = [p["first"], "repr" if p["first"] == "a" else "a"]
    mode = p["mode"]
    if mode == "vertical":
        out = (
            pl.LazyFrame({"a": p["a"], "fb": p["fallback"]})
            .select(pl.col("a").str.concat("-").fill_null(pl.col("fb").cast(pl.Utf8)).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    if mode == "join":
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
            .select(pl.col("a_repr").fill_null(pl.col("fb").cast(pl.Utf8)).alias("out"))
            .collect()
        )
        return sorted(out["out"].to_list(), key=str)
    out = (
        pl.LazyFrame({"a": p["a"], "repr": p["repr"], "fb": p["fallback"]})
        .select(pl.concat_str(cols, separator=" - ").fill_null(pl.col("fb").cast(pl.Utf8)).alias("out"))
        .collect()
    )
    return sorted(out["out"].to_list(), key=str)
