"""pandas #49159: multi-block .loc / .iloc assignment with a column list stores raw nanosecond integers."""
import datetime


def cases():
    t3 = ["2022-10-15 11:00:00", "2022-10-15 12:00:00", "2022-10-15 13:00:00"]
    return [
        ("loc, datetime64[ns] + int block, list rows & 1-col list, Series", True,
         {"kind": "dt", "layout": "mixed", "op": "loc", "rows": "list", "sel": [1, 2],
          "cols": "list1", "rhs": "series", "items": t3, "shift_hours": 24}),
        ("loc, timedelta64[ns] + float block, mask rows & 1-col list, Series", True,
         {"kind": "td", "layout": "mixed_float", "op": "loc", "rows": "mask", "sel": [0, 2],
          "cols": "list1", "rhs": "series", "items": [24, 48, 72], "shift_hours": 6}),
        ("iloc, datetime64[ns] multi-block, slice rows & 1-col list, 2D ndarray", True,
         {"kind": "dt", "layout": "unconsolidated", "op": "iloc", "rows": "slice", "sel": [1, 2],
          "cols": "list1", "rhs": "nd2d", "items": t3, "shift_hours": 48}),
        ("loc, 2 datetime64[ns] cols + int block, slice rows & 2-col list, 2D ndarray", True,
         {"kind": "dt", "layout": "mixed3", "op": "loc", "rows": "slice", "sel": [1, 2],
          "cols": "list2", "rhs": "nd2d", "items": t3, "shift_hours": 12}),
        ("single-block DataFrame with list keys", False,
         {"kind": "dt", "layout": "single", "op": "loc", "rows": "list", "sel": [1, 2],
          "cols": "list1", "rhs": "series", "items": t3, "shift_hours": 24}),
        ("scalar column key on multi-block DataFrame", False,
         {"kind": "dt", "layout": "mixed", "op": "loc", "rows": "list", "sel": [1, 2],
          "cols": "scalar", "rhs": "series", "items": t3, "shift_hours": 24}),
        ("row slice on .loc with Series RHS", False,
         {"kind": "dt", "layout": "mixed", "op": "loc", "rows": "slice", "sel": [1, 2],
          "cols": "list1", "rhs": "series", "items": t3, "shift_hours": 24}),
        ("DataFrame RHS on multi-block DataFrame", False,
         {"kind": "td", "layout": "mixed", "op": "loc", "rows": "list", "sel": [1, 2],
          "cols": "list1", "rhs": "df", "items": [24, 48, 72], "shift_hours": 6}),
    ]


def _make_df(p):
    import pandas as pd

    base = pd.to_datetime(p["items"]) if p["kind"] == "dt" else pd.to_timedelta([f"{h} hours" for h in p["items"]])
    lay = p["layout"]
    if lay == "single":
        return pd.DataFrame({"a": base})
    if lay == "mixed":
        return pd.DataFrame({"a": base, "b": list(range(len(p["items"])))})
    if lay == "mixed_float":
        return pd.DataFrame({"a": base, "b": [float(i) for i in range(len(p["items"]))]})
    if lay == "unconsolidated":
        df = pd.DataFrame({"a": base})
        df["c"] = base
        return df
    return pd.DataFrame({"a": base, "b": list(range(len(p["items"]))), "c": base})


def _row_indexer(p, n):
    import pandas as pd

    sel = p["sel"]
    if p["rows"] == "list":
        return list(sel)
    if p["rows"] == "mask":
        return [i in sel for i in range(n)]
    if p["rows"] == "index":
        return pd.Index(sel)
    lo, hi = min(sel), max(sel)
    return slice(lo, hi) if p["op"] == "loc" else slice(lo, hi + 1)


def _rhs(df, p):
    import numpy as np
    import pandas as pd

    delta = pd.Timedelta(hours=p["shift_hours"])
    shifted = df["a"] + delta
    sub = shifted.iloc[p["sel"]]
    if p["rhs"] == "series":
        return sub.to_numpy() if p["op"] == "iloc" else shifted
    if p["rhs"] == "df":
        if p["cols"] == "list2":
            return pd.DataFrame({"a": sub, "c": sub})
        return pd.DataFrame({"a": sub})
    col1 = sub.to_numpy().reshape(len(p["sel"]), 1)
    return np.hstack([col1, col1]) if p["cols"] == "list2" else col1


def observed(p):
    df = _make_df(p)
    r_idx = _row_indexer(p, len(p["items"]))
    val = _rhs(df, p)

    if p["op"] == "loc":
        c_key = ["a"] if p["cols"] == "list1" else (["a", "c"] if p["cols"] == "list2" else "a")
        df.loc[r_idx, c_key] = val
    else:
        c_key = [0] if p["cols"] == "list1" else ([0, 2] if p["cols"] == "list2" else 0)
        df.iloc[r_idx, c_key] = val

    out = [str(v) for v in df["a"].tolist()]
    if p["cols"] == "list2":
        out += [str(v) for v in df["c"].tolist()]
    return out


def _fmt_td(total_hours):
    days, hours = divmod(total_hours, 24)
    return f"{days} days {hours:02d}:00:00"


def expected(p):
    delta_h = p["shift_hours"]
    hit = set(p["sel"])
    col_out = []
    for i, item in enumerate(p["items"]):
        if p["kind"] == "dt":
            dt = datetime.datetime.fromisoformat(item)
            if i in hit:
                dt += datetime.timedelta(hours=delta_h)
            col_out.append(dt.isoformat(sep=" "))
        else:
            h = item + (delta_h if i in hit else 0)
            col_out.append(_fmt_td(h))
    return col_out + col_out if p["cols"] == "list2" else col_out
