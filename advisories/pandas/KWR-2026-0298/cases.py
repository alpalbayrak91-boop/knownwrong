"""RollingGroupby.corr() and .cov() mix groups when group rows are interleaved (GH#43386)."""


def cases():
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
    contiguous_unsorted = {
        "a": ["g2", "g2", "g2", "g1", "g1", "g1"],
        "x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
        "y": [2.0, 5.0, 4.0, 1.0, 3.0, 7.0],
    }
    return [
        ("interleaved, corr, window 2", True, {"df": interleaved, "window": 2, "method": "corr", "sort": True, "select": True}),
        ("interleaved, cov, window 2", True, {"df": interleaved, "window": 2, "method": "cov", "sort": True, "select": True}),
        ("interleaved, corr, window 3, sort=False", True, {"df": interleaved, "window": 3, "method": "corr", "sort": False, "select": False}),
        ("sorted by group, corr, window 2", False, {"df": sorted_by_group, "window": 2, "method": "corr", "sort": True, "select": True}),
        ("sorted by group, cov, window 3", False, {"df": sorted_by_group, "window": 3, "method": "cov", "sort": True, "select": False}),
        ("contiguous unsorted groups (g2 then g1), sort=False, corr", False, {"df": contiguous_unsorted, "window": 2, "method": "corr", "sort": False, "select": True}),
    ]


def expected(p):
    # Each trailing window contains only earlier rows from that row's group,
    # in original frame order, with min_periods=2.
    df, w, method = p["df"], p["window"], p["method"]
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
            out.append(None)
            continue
        xs = [r[0] for r in window_rows]
        ys = [r[1] for r in window_rows]
        n = len(xs)
        mx = sum(xs) / n
        my = sum(ys) / n
        cov_num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
        if method == "cov":
            out.append(float(cov_num / (n - 1)))
        else:
            vx = sum((x - mx) ** 2 for x in xs)
            vy = sum((y - my) ** 2 for y in ys)
            out.append(float(cov_num / (vx * vy) ** 0.5) if vx > 0 and vy > 0 else None)
    return out


def observed(p):
    import pandas as pd

    df = pd.DataFrame(p["df"])
    g = df.groupby("a", sort=p.get("sort", True))
    if p.get("select", True):
        g = g[["x", "y"]]
    result = getattr(g.rolling(p["window"], min_periods=2), p["method"])()
    corr = result.xs("y", level=-1)["x"].droplevel(0)
    return [None if v != v else float(v) for v in corr.reindex(df.index)]


def same(a, b):
    # Allow 1e-9 relative tolerance because pandas rolling corr/cov can differ
    # from direct two-pass computation by ~1e-15 (e.g. 1.0000000000000007 vs 1.0).
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x is None or y is None:
            if x != y:
                return False
        elif abs(x - y) > 1e-9 * max(1.0, abs(y)):
            return False
    return True
