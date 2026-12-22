"""No-index pivot_table count margins count aggregated cells instead of source rows."""


def cases():
    return [
        ("first column group has two rows", True,
         {"y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9]}),
        ("first column group has three rows", True,
         {"y": [3, 3, 3, 4], "z": [5, 5, 5, 6], "w": [7, 8, 9, 10]}),
        ("both column groups have two rows", True,
         {"y": [3, 3, 4, 4], "z": [5, 5, 6, 6], "w": [7, 8, 9, 10]}),
        ("an explicit index gives correct margins", False,
         {"x": [1, 1, 2], "y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9]}),
        ("margins disabled gives correct group counts", False,
         {"y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "margins": False}),
        ("sum margins are associative and already correct", False,
         {"y": [3, 3, 4], "z": [5, 5, 6], "w": [7, 8, 9],
          "aggfunc": "sum"}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({key: p[key] for key in ("x", "y", "z", "w") if key in p})
    kwargs = {
        "columns": ["y", "z"],
        "values": "w",
        "aggfunc": p.get("aggfunc", "count"),
        "margins": p.get("margins", True),
    }
    if "x" in p:
        kwargs["index"] = "x"
    table = df.pivot_table(**kwargs)

    if "x" in p:
        # With an explicit index, the last row contains each column's grand
        # margin followed by the overall grand total.
        return [int(value) for value in table.iloc[-1].tolist()]
    if not p.get("margins", True):
        # Without margins, return the ordinary count for each complete column key.
        return [int(value) for value in table.iloc[0].tolist()]

    # Return the All subcolumn belonging to each first-level column group.
    groups = sorted(set(p["y"]))
    return [int(table[(group, "All")].iloc[0]) for group in groups]


def expected(p):
    # pandas documents margins=True as adding "all row / columns (e.g. for
    # subtotal / grand totals)". Thus a count margin counts non-null source
    # values in its group, rather than cells in the already aggregated table.
    pairs = sorted(set(zip(p["y"], p["z"])))
    pair_counts = [
        sum(
            1
            for y, z, w in zip(p["y"], p["z"], p["w"])
            if y == pair[0] and z == pair[1] and w is not None
        )
        for pair in pairs
    ]

    if "x" in p:
        total = sum(1 for w in p["w"] if w is not None)
        return pair_counts + [total]
    if not p.get("margins", True):
        return pair_counts

    groups = sorted(set(p["y"]))
    if p.get("aggfunc", "count") == "sum":
        return [
            sum(w for y, w in zip(p["y"], p["w"])
                if y == group and w is not None)
            for group in groups
        ]
    return [
        sum(1 for y, w in zip(p["y"], p["w"])
            if y == group and w is not None)
        for group in groups
    ]
