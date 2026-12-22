"""A positive-offset slice followed by first() is wrong inside polars group_by."""


def cases():
    return [
        ("first group leaks the next group's value", True,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"],
          "values": [31, 21, 32], "offset": 1}),
        ("positive offset is in range for every group", True,
         {"ids": [1, 1, 2, 2], "names": ["A", "B", "C", "D"],
          "values": [31, 21, 32, 12], "offset": 1}),
        ("single group with positive offset in range", True,
         {"ids": [1, 1, 1], "names": ["A", "B", "C"],
          "values": [3, 1, 2], "offset": 2}),
        ("zero offset with several groups", False,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"],
          "values": [31, 21, 32], "offset": 0}),
        ("positive offset but every slice is empty", False,
         {"ids": [1, 1, 2], "names": ["A", "B", "C"],
          "values": [31, 21, 32], "offset": 2}),
        ("zero offset with a single group", False,
         {"ids": [1, 1, 1], "names": ["A", "B", "C"],
          "values": [3, 1, 2], "offset": 0}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame({"id": p["ids"], "name": p["names"], "value": p["values"]})
    out = df.group_by("id", maintain_order=True).agg(
        x=pl.col("name").sort_by("value").slice(p["offset"], 1).first()
    )
    return [None if value is None else str(value) for value in out["x"].to_list()]


def expected(p):
    # Documented semantics: "slice" keeps length items starting at offset, and
    # "first" returns the first remaining item, or null when the slice is empty.
    # Thus each group is sorted by value and its element at offset is selected.
    groups = {}
    group_order = []
    for key, name, value in zip(p["ids"], p["names"], p["values"]):
        if key not in groups:
            groups[key] = []
            group_order.append(key)
        groups[key].append((value, name))

    result = []
    for key in group_order:
        ordered = [name for _, name in sorted(groups[key])]
        offset = p["offset"]
        result.append(ordered[offset] if offset < len(ordered) else None)
    return result
