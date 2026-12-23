"""polars: a lazy sort is ignored by group_by + cum_sum(...).sum(), giving a wrong total."""


def cases():
    return [
        # The lazy sort changes the evaluation order required by cum_sum.
        ("lazy sort, cum_sum sum, 2 rows", True,
         {"rows": [[0, 1, 0], [10, 0, 0]],
          "sort_by": "id", "group": "grp", "val": "val"}),
        ("lazy sort, cum_sum sum, 3 rows", True,
         {"rows": [[5, 2, 0], [1, 0, 0], [4, 1, 0]],
          "sort_by": "id", "group": "grp", "val": "val"}),
        ("lazy sort, cum_sum sum, two groups", True,
         {"rows": [[3, 1, 0], [7, 0, 0], [2, 3, 1], [8, 2, 1]],
          "sort_by": "id", "group": "grp", "val": "val"}),
        # Near misses: sort eagerly, use an order-independent aggregate, or
        # supply rows that are already in the requested sorted order.
        ("eager sort then lazy, cum_sum sum", False,
         {"rows": [[0, 1, 0], [10, 0, 0]],
          "sort_by": "id", "group": "grp", "val": "val", "eager_sort": True}),
        ("lazy sort, plain sum (no cum_sum)", False,
         {"rows": [[0, 1, 0], [10, 0, 0]],
          "sort_by": "id", "group": "grp", "val": "val", "plain_sum": True}),
        ("lazy sort, cum_sum sum, already sorted input", False,
         {"rows": [[10, 0, 0], [0, 1, 0]],
          "sort_by": "id", "group": "grp", "val": "val"}),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({
        "val": [r[0] for r in p["rows"]],
        "id": [r[1] for r in p["rows"]],
        "grp": [r[2] for r in p["rows"]],
    })
    if p.get("eager_sort"):
        lf = df.sort(p["sort_by"]).lazy()
    else:
        lf = df.lazy().sort(p["sort_by"])

    if p.get("plain_sum"):
        agg = pl.col(p["val"]).sum()
    else:
        agg = pl.cum_sum(p["val"]).sum()

    out = lf.group_by(p["group"]).agg(agg).sort(p["group"]).collect()
    return {
        str(group): int(value)
        for group, value in zip(out[p["group"]].to_list(), out[p["val"]].to_list())
    }


def expected(p):
    # The API describes sort as "Sort the LazyFrame by the given columns" and
    # cum_sum as "Get an array with the cumulative sum computed at every element."
    # Thus running totals are evaluated after sorting. A plain sum is instead
    # order-independent and is just the sum of each group's values.
    rows = sorted(p["rows"], key=lambda r: r[1])
    groups = {}
    for value, _sort_key, group in rows:
        groups.setdefault(str(group), []).append(value)

    result = {}
    for group, values in groups.items():
        if p.get("plain_sum"):
            result[group] = sum(values)
            continue
        running = 0
        total = 0
        for value in values:
            running += value
            total += running
        result[group] = total
    return result
