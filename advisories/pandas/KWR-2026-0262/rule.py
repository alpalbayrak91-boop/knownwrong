import random


def sample(rng: random.Random):
    kind = rng.choice(["dt", "td"])
    layout = rng.choice(["single", "mixed", "mixed_float", "unconsolidated", "mixed3"])
    op = rng.choice(["loc", "iloc"])
    rows = rng.choice(["list", "mask", "index", "slice"])
    n = rng.randint(3, 5)

    if kind == "dt":
        base_year = rng.choice([2020, 2021, 2022])
        items = [f"{base_year}-10-{10 + i:02d} {10 + i:02d}:00:00" for i in range(n)]
    else:
        items = [24 * (i + 1) + rng.choice([0, 3]) for i in range(n)]

    if rows == "slice":
        lo = rng.randint(0, n - 2)
        hi = rng.randint(lo, n - 1)
        sel = list(range(lo, hi + 1))
    else:
        k = rng.randint(1, n)
        sel = sorted(rng.sample(range(n), k=k))

    if layout == "mixed3" and rng.random() < 0.45:
        cols = "list2"
    else:
        cols = rng.choice(["list1", "list1", "scalar"])

    if cols == "scalar":
        rhs = "series" if layout == "single" else rng.choice(["series", "nd2d"])
    elif cols == "list2":
        rhs = rng.choice(["nd2d", "nd2d", "df"]) if op == "loc" else "nd2d"
    elif op == "iloc":
        rhs = "nd2d"
    else:
        rhs = rng.choice(["series", "nd2d", "df"])

    return {
        "kind": kind,
        "layout": layout,
        "op": op,
        "rows": rows,
        "sel": sel,
        "cols": cols,
        "rhs": rhs,
        "items": items,
        "shift_hours": rng.choice([6, 12, 24, 48]),
    }


def applies(p):
    if p["layout"] == "single" or p["rhs"] == "df" or not p["sel"]:
        return False
    if p["rhs"] == "nd2d":
        return True
    return p["op"] == "loc" and p["cols"] != "scalar" and p["rows"] != "slice" and p["rhs"] == "series"


def workaround(p):
    import numpy as np
    import pandas as pd

    base = pd.to_datetime(p["items"]) if p["kind"] == "dt" else pd.to_timedelta([f"{h} hours" for h in p["items"]])
    lay = p["layout"]
    if lay == "single":
        df = pd.DataFrame({"a": base})
    elif lay == "mixed":
        df = pd.DataFrame({"a": base, "b": list(range(len(p["items"])))})
    elif lay == "mixed_float":
        df = pd.DataFrame({"a": base, "b": [float(i) for i in range(len(p["items"]))]})
    elif lay == "unconsolidated":
        df = pd.DataFrame({"a": base})
        df["c"] = base
    else:
        df = pd.DataFrame({"a": base, "b": list(range(len(p["items"]))), "c": base})

    n = len(p["items"])
    sel = p["sel"]
    if p["rows"] == "list":
        r_idx = list(sel)
    elif p["rows"] == "mask":
        r_idx = [i in sel for i in range(n)]
    elif p["rows"] == "index":
        r_idx = pd.Index(sel)
    else:
        lo, hi = min(sel), max(sel)
        r_idx = slice(lo, hi) if p["op"] == "loc" else slice(lo, hi + 1)

    delta = pd.Timedelta(hours=p["shift_hours"])
    shifted = df["a"] + delta
    sub = shifted.iloc[sel]
    if p["rhs"] == "series":
        val = sub.to_numpy() if p["op"] == "iloc" else shifted
    elif p["rhs"] == "df":
        val = pd.DataFrame({"a": sub, "c": sub}) if p["cols"] == "list2" else pd.DataFrame({"a": sub})
    else:
        col1 = sub.to_numpy().reshape(len(sel), 1)
        val = np.hstack([col1, col1]) if p["cols"] == "list2" else col1

    if p["op"] == "loc":
        targets = ["a"] if p["cols"] in ("list1", "scalar") else ["a", "c"]
        for j, col in enumerate(targets):
            v_col = val[:, j] if isinstance(val, np.ndarray) else (val[col] if isinstance(val, pd.DataFrame) else val)
            df.loc[r_idx, col] = v_col
    else:
        targets = [0] if p["cols"] in ("list1", "scalar") else [0, 2]
        for j, col in enumerate(targets):
            v_col = val[:, j] if isinstance(val, np.ndarray) else val
            df.iloc[r_idx, col] = v_col

    out = [str(v) for v in df["a"].tolist()]
    if p["cols"] == "list2":
        out += [str(v) for v in df["c"].tolist()]
    return out
