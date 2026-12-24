"""Condition and workaround for KWR-2026-0117."""

_SENTINEL = "\uffff__NA__"


def sample(rng):
    fn = rng.choice(["pivot_table", "df_pivot_table", "crosstab"])
    if fn == "crosstab":
        aggfunc = rng.choice([None, "sum", "count", "mean", "max"])
    else:
        aggfunc = rng.choice(["sum", "count", "mean", "max", "min"])
    dropna = rng.choice([False, False, True])
    margins = rng.choice([True, True, False])
    na_mode = rng.choice(["none", "col", "row", "both"])

    n_rows = rng.randint(3, 6)
    rows = [["a", "x", rng.randint(1, 9)]]
    for _ in range(n_rows - 1):
        g1 = rng.choice(["a", "b", "c"])
        g2 = rng.choice(["x", "y", "z"])
        v = rng.randint(1, 9)
        rows.append([g1, g2, v])
    if na_mode == "col":
        rows[1][1] = None
    elif na_mode == "row":
        rows[1][0] = None
    elif na_mode == "both":
        rows[1][0] = None
        rows[2][1] = None

    return {
        "fn": fn,
        "rows": rows,
        "aggfunc": aggfunc,
        "dropna": dropna,
        "margins": margins,
    }


def applies(p):
    if not p.get("margins", True) or p.get("dropna", False):
        return False
    return any(r[0] is None or r[1] is None for r in p["rows"])


def workaround(p):
    import pandas as pd

    rows = [[_SENTINEL if r[0] is None else r[0], _SENTINEL if r[1] is None else r[1], r[2]]
            for r in p["rows"]]
    df = pd.DataFrame(rows, columns=["g1", "g2", "v"])
    fn = p.get("fn", "pivot_table")
    aggfunc = p.get("aggfunc", "sum")
    dropna = p.get("dropna", False)
    margins = p.get("margins", True)
    if fn == "crosstab":
        table = pd.crosstab(
            df["g1"], df["g2"],
            values=df["v"] if aggfunc is not None else None,
            aggfunc=aggfunc,
            dropna=dropna,
            margins=margins,
        )
    elif fn == "df_pivot_table":
        table = df.pivot_table(
            index="g1", columns="g2", values="v",
            aggfunc=aggfunc, dropna=dropna, margins=margins,
        )
    else:
        table = pd.pivot_table(
            df, index="g1", columns="g2", values="v",
            aggfunc=aggfunc, dropna=dropna, margins=margins,
        )
    return [
        [None if pd.isna(x) else round(float(x), 8) for x in row]
        for row in table.to_numpy().tolist()
    ]
