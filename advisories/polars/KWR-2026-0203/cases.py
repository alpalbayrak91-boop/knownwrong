"""polars.DataFrame.top_k with reverse=False returns bottom-k values after a prior sort on the same column."""


def cases():
    return [
        ("descending presort, default reverse", True,
         {"a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": True, "descending": True, "reverse": False}),
        ("ascending presort, default reverse", True,
         {"a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": True, "descending": False, "reverse": False}),
        ("descending presort with duplicate keys", True,
         {"a": [1, 2, 2], "b": [1, 2, 3], "k": 2,
          "presort": True, "descending": True, "reverse": False}),
        ("descending presort, reverse=True asks for smallest", False,
         {"a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": True, "descending": True, "reverse": True}),
        ("no presort, default reverse", False,
         {"a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 2,
          "presort": False, "descending": True, "reverse": False}),
        ("descending presort, k equals frame height", False,
         {"a": [1, 5, 9, 10], "b": [1, 5, 9, 20], "k": 4,
          "presort": True, "descending": True, "reverse": False}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"a": p["a"], "b": p["b"]})
    if p["presort"]:
        df = df.sort(by="a", descending=p["descending"])
    out = df.top_k(k=p["k"], by="a", reverse=p["reverse"])
    return sorted(out["a"].to_list())


def expected(p):
    # Documented rule: top_k returns the k largest elements; with reverse=True,
    # the k smallest elements are returned instead. Existing row order is irrelevant.
    # Sorting the selected values compares the selected multiset and retains duplicates.
    ordered = sorted(p["a"], reverse=not p["reverse"])
    return sorted(ordered[:p["k"]])
