"""Condition and workaround for KWR-2026-0034."""


def sample(rng):
    cats = ["a", "b", "c"] if rng.choice([True, False]) else ["a", "b"]
    left_cats = list(cats)
    if rng.choice([True, True, False]):
        right_cats = list(reversed(cats))
    else:
        right_cats = list(cats)

    by = rng.choice([["c1", "c2"], ["c1", "c2"], ["c1"]])
    direction = rng.choice(["backward", "forward", "nearest"])
    use_lr_by = rng.choice([False, True])
    allow_exact = rng.choice([True, False])
    tolerance = rng.choice([None, 5])

    # Build sorted timestamps on left and right with distinct right values
    left = []
    t = 1
    for i in range(rng.randint(2, 4)):
        t += rng.randint(1, 2)
        left.append([rng.choice(cats), rng.choice(["x", "y"]), t, i])
    right = []
    t = 0
    for i in range(rng.randint(2, 4)):
        t += rng.randint(1, 2)
        right.append([rng.choice(cats), rng.choice(["x", "y"]), t, (i + 1) * 10])

    return {
        "left": left,
        "right": right,
        "left_cats": left_cats,
        "right_cats": right_cats,
        "by": by,
        "direction": direction,
        "use_lr_by": use_lr_by,
        "allow_exact_matches": allow_exact,
        "tolerance": tolerance,
    }


def applies(p):
    if len(p["by"]) < 2:
        return False
    lc, rc = p["left_cats"], p["right_cats"]
    if lc == rc or set(lc) != set(rc):
        return False
    used = {r[0] for r in p["left"]} | {r[0] for r in p["right"]}
    return any(lc.index(c) != rc.index(c) for c in used)


def workaround(p):
    import pandas as pd

    lcols = ["k1", "k2", "t", "v"] if p.get("use_lr_by") else ["c1", "c2", "t", "v"]
    rcols = ["m1", "m2", "t", "v"] if p.get("use_lr_by") else ["c1", "c2", "t", "v"]
    left = pd.DataFrame(p["left"], columns=lcols)
    right = pd.DataFrame(p["right"], columns=rcols)
    common = pd.CategoricalDtype(p["left_cats"])
    left[lcols[0]] = left[lcols[0]].astype(common)
    right[rcols[0]] = right[rcols[0]].astype(common)
    kw = {
        "on": "t",
        "direction": p["direction"],
        "suffixes": ("_left", "_right"),
        "allow_exact_matches": p.get("allow_exact_matches", True),
    }
    if p.get("tolerance") is not None:
        kw["tolerance"] = p["tolerance"]
    if p.get("use_lr_by"):
        kw["left_by"] = lcols[:len(p["by"])]
        kw["right_by"] = rcols[:len(p["by"])]
    else:
        kw["by"] = p["by"]
    out = pd.merge_asof(left, right, **kw)
    return [None if pd.isna(x) else float(x) for x in out["v_right"]]
