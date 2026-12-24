import random


def sample(rng: random.Random):
    mode = rng.choice(["ewm", "rolling", "cum_sum", "shift", "diff", "plain"])
    derive = rng.choice(["abs", "sign"])
    ctx = rng.choice(["over", "over", "group_by", "none"])
    over = ctx == "over"
    group_by = ctx == "group_by"
    rebuilt = rng.choice([False, False, True])
    n_groups = rng.choice([1, 2, 3])
    labels = ["a", "b", "c"][:n_groups]
    g = []
    for lbl in labels:
        g.extend([lbl] * rng.choice([1, 2, 3, 4]))
    if rng.random() < 0.5:
        rng.shuffle(g)
    if derive == "sign":
        x = [rng.choice([-10.0, -5.0, -2.0, -1.0, 1.0, 2.0, 5.0, 10.0]) + i * 0.5 for i in range(len(g))]
    else:
        x = [float(rng.randint(1, 20) * (i + 1)) * rng.choice([-1.0, 1.0]) for i in range(len(g))]
    return {"g": g, "x": x, "mode": mode, "derive": derive, "over": over, "group_by": group_by, "rebuilt": rebuilt}


def applies(p):
    if (not p["over"] and not p.get("group_by")) or p["rebuilt"] or p["mode"] == "plain":
        return False
    counts = {}
    for key in p["g"]:
        counts[key] = counts.get(key, 0) + 1
    return any(c >= 2 for c in counts.values())


def workaround(p):
    import polars as pl

    df = pl.DataFrame({"g": p["g"], "x": p["x"]}, schema={"g": pl.String, "x": pl.Float64})
    mode = p["mode"]
    derive = p.get("derive", "sign")
    if mode == "rolling":
        v = pl.col("x").rolling_mean(window_size=2)
    elif mode == "cum_sum":
        v = pl.col("x").cum_sum()
    elif mode == "shift":
        v = pl.col("x").shift(1)
    elif mode == "diff":
        v = pl.col("x").diff()
    elif mode == "plain":
        v = pl.col("x")
    else:
        v = pl.col("x").ewm_mean(span=2, min_samples=2)

    d = v.abs() if derive == "abs" else v.sign()
    ext = pl.struct(v.alias("v"), d.alias("sgn")).alias("m")
    if p.get("group_by"):
        out = df.group_by("g", maintain_order=True).agg(ext).explode("m").unnest("m")
    else:
        expr = ext.over("g") if p["over"] else ext
        out = df.select("g", expr).unnest("m")
    return [None if val is None else float(val) for val in out["sgn"].to_list()]
