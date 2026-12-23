"""DataFrameGroupBy.describe treats a numeric key as data when as_index=False."""


def cases():
    two_groups = [[1, 2.0], [1, 4.0], [3, 6.0]]
    one_group = [[5, 1.0], [5, 3.0], [5, 7.0]]
    three_groups = [[2, 2.0], [1, 1.0], [2, 4.0], [3, 9.0], [1, 5.0]]
    return [
        ("as_index=False, two groups", True,
         {"rows": two_groups, "key": "A", "val": "B", "as_index": False}),
        ("as_index=False, one group", True,
         {"rows": one_group, "key": "A", "val": "B", "as_index": False}),
        ("as_index=False, unsorted three groups", True,
         {"rows": three_groups, "key": "A", "val": "B", "as_index": False}),
        ("as_index=True, two groups", False,
         {"rows": two_groups, "key": "A", "val": "B", "as_index": True}),
        ("as_index=True, one group", False,
         {"rows": one_group, "key": "A", "val": "B", "as_index": True}),
        ("as_index=True, unsorted three groups", False,
         {"rows": three_groups, "key": "A", "val": "B", "as_index": True}),
    ]


def observed(p):
    import pandas as pd
    df = pd.DataFrame(p["rows"], columns=[p["key"], p["val"]])
    out = df.groupby(p["key"], as_index=p["as_index"]).describe()
    # Compare top-level column labels and all values. With as_index=True the
    # group labels are in the index and therefore are not part of to_numpy().
    columns = [
        str(col[0]) if isinstance(col, tuple) else str(col)
        for col in out.columns
    ]
    return {"columns": columns, "values": out.to_numpy().tolist()}


def expected(p):
    # pandas documents as_index=False as "SQL-style" grouped output: the group
    # labels occupy a regular key column. describe() summarises the remaining
    # numeric columns as count, mean, sample std, min, quartiles/median, max.
    groups = {}
    for key, value in p["rows"]:
        groups.setdefault(key, []).append(value)

    def stats(values):
        xs = sorted(values)
        n = len(xs)
        mean = sum(xs) / n
        if n == 1:
            std = float("nan")
        else:
            std = (sum((x - mean) ** 2 for x in xs) / (n - 1)) ** 0.5

        def quantile(frac):
            # describe()'s default linear interpolation on the sorted sample.
            pos = frac * (n - 1)
            lo = int(pos)
            hi = min(lo + 1, n - 1)
            return xs[lo] + (pos - lo) * (xs[hi] - xs[lo])

        return [
            float(n), mean, std, xs[0], quantile(0.25),
            quantile(0.5), quantile(0.75), xs[-1],
        ]

    keys = sorted(groups)
    described_columns = [p["val"]] * 8
    if p["as_index"]:
        # Keys are in the index, so only the value-column statistics are values.
        return {
            "columns": described_columns,
            "values": [stats(groups[key]) for key in keys],
        }
    return {
        "columns": [p["key"]] + described_columns,
        "values": [
            [float(key)] + stats(groups[key])
            for key in keys
        ],
    }


def same(a, b):
    if a["columns"] != b["columns"]:
        return False
    rows_a, rows_b = a["values"], b["values"]
    if len(rows_a) != len(rows_b):
        return False
    for row_a, row_b in zip(rows_a, rows_b):
        if len(row_a) != len(row_b):
            return False
        for x, y in zip(row_a, row_b):
            x_nan = x != x
            y_nan = y != y
            if x_nan or y_nan:
                if x_nan != y_nan:
                    return False
            elif abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
                return False
    return True
