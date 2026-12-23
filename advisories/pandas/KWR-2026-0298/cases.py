"""RollingGroupby.corr mixes groups when the frame is not sorted by the group key."""


def cases():
    # Within each group, y is an affine function of x. Interleaving the groups
    # makes windows over physical row order tell a different story.
    interleaved = {
        "a": ["g1", "g2", "g1", "g2", "g1", "g2", "g1", "g2"],
        "x": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0, 4.0, 40.0],
        "y": [2.0, 5.0, 4.0, 6.0, 6.0, 7.0, 8.0, 8.0],
    }
    sorted_by_group = {
        "a": ["g1", "g1", "g1", "g1", "g2", "g2", "g2", "g2"],
        "x": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0, 30.0, 40.0],
        "y": [2.0, 4.0, 6.0, 8.0, 5.0, 6.0, 7.0, 8.0],
    }
    interleaved2 = {
        "a": ["g2", "g1", "g2", "g1", "g2", "g1"],
        "x": [5.0, 1.0, 6.0, 2.0, 7.0, 3.0],
        "y": [1.0, 3.0, 2.0, 5.0, 4.0, 7.0],
    }
    sorted2 = {
        "a": ["g1", "g1", "g1", "g2", "g2", "g2"],
        "x": [1.0, 2.0, 3.0, 5.0, 6.0, 7.0],
        "y": [3.0, 5.0, 7.0, 1.0, 2.0, 4.0],
    }
    return [
        ("interleaved, window 2", True, {"df": interleaved, "window": 2}),
        ("interleaved, window 3", True, {"df": interleaved, "window": 3}),
        ("interleaved, window 4", True, {"df": interleaved, "window": 4}),
        ("another interleaving, window 2", True, {"df": interleaved2, "window": 2}),
        ("sorted by group, window 2", False, {"df": sorted_by_group, "window": 2}),
        ("sorted by group, window 3", False, {"df": sorted_by_group, "window": 3}),
        ("sorted by group, window 4", False, {"df": sorted_by_group, "window": 4}),
        ("second frame sorted by group", False, {"df": sorted2, "window": 2}),
    ]


def expected(p):
    # GroupBy.rolling is documented as providing "rolling functionality per group".
    # Thus each trailing window contains only earlier rows from that row's group,
    # in original frame order. observed() sets min_periods=2, so a two-row window
    # is enough. The value below is Pearson's product-moment correlation.
    df, w = p["df"], p["window"]
    groups = {}
    for a, x, y in zip(df["a"], df["x"], df["y"]):
        groups.setdefault(a, []).append((x, y))

    seen = {g: 0 for g in groups}
    out = []
    for a in df["a"]:
        rows = groups[a]
        i = seen[a]
        seen[a] += 1
        window_rows = rows[max(0, i - w + 1):i + 1]
        if len(window_rows) < 2:
            out.append(float("nan"))
            continue
        xs = [r[0] for r in window_rows]
        ys = [r[1] for r in window_rows]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        vx = sum((x - mx) ** 2 for x in xs)
        vy = sum((y - my) ** 2 for y in ys)
        out.append(cov / (vx * vy) ** 0.5 if vx > 0 and vy > 0 else float("nan"))
    return out


def observed(p):
    import pandas as pd

    df = pd.DataFrame(p["df"])
    result = (
        df.groupby("a")[["x", "y"]]
        .rolling(p["window"], min_periods=2)
        .corr()
    )
    # Each row of the pairwise result has a small correlation matrix. Select the
    # x/y off-diagonal value, then restore original frame order for comparison.
    corr = result.xs("y", level=-1)["x"].droplevel(0)
    return [float(v) for v in corr.reindex(df.index)]
