"""Single-level Index.sortlevel and sort_index(level=...) must unwrap ascending=[False]."""


def cases():
    return [
        ("DataFrame sort_index axis=0 level=0 ascending=[False]", True,
         {"kind": "df", "idx": [2, 1, 3], "level": 0, "asc": [False], "axis": 0}),
        ("DataFrame sort_index axis=1 level=0 ascending=[False]", True,
         {"kind": "df", "idx": [2, 1, 3], "level": 0, "asc": [False], "axis": 1}),
        ("Series sort_index level=0 ascending=[False]", True,
         {"kind": "series", "idx": [3, 1, 2], "level": 0, "asc": [False], "axis": 0}),
        ("Index.sortlevel ascending=[False]", True,
         {"kind": "index", "idx": [2, 3, 1], "level": 0, "asc": [False], "axis": 0}),
        ("DataFrame sort_index level=0 ascending=False (bool)", False,
         {"kind": "df", "idx": [2, 1, 3], "level": 0, "asc": False, "axis": 0}),
        ("DataFrame sort_index level=0 ascending=[True]", False,
         {"kind": "df", "idx": [2, 1, 3], "level": 0, "asc": [True], "axis": 0}),
        ("Single-level all-equal index", False,
         {"kind": "df", "idx": [1, 1, 1], "level": 0, "asc": [False], "axis": 0}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.Index(p["idx"])
    k = p["kind"]
    if k == "index":
        out, _ = idx.sortlevel(ascending=p["asc"])
        return out.tolist()
    if k == "series":
        s = pd.Series(range(len(idx)), index=idx)
        return s.sort_index(level=p["level"], ascending=p["asc"]).index.tolist()
    if p["axis"] == 1:
        df = pd.DataFrame([list(range(len(idx)))], columns=idx)
        return df.sort_index(axis=1, level=p["level"], ascending=p["asc"]).columns.tolist()
    df = pd.DataFrame({"v": range(len(idx))}, index=idx)
    return df.sort_index(axis=0, level=p["level"], ascending=p["asc"]).index.tolist()


def expected(p):
    asc = p["asc"][0] if isinstance(p["asc"], list) else p["asc"]
    return sorted(p["idx"], reverse=not asc)
