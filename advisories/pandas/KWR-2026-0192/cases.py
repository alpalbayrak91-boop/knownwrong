"""pandas 1.1.0: groupby.agg with cumulative function lists collapses rows."""


def cases():
    return [
        ("cummax+cumsum, two groups", True,
         {"keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2],
          "funcs": ["cummax", "cumsum"]}),
        ("cumsum+cummax, unequal group sizes", True,
         {"keys": [1, 1, 1, 2, 2], "vals": [2, 4, 1, 5, 3],
          "funcs": ["cumsum", "cummax"]}),
        ("cummin+cumsum, two groups", True,
         {"keys": [1, 1, 2, 2, 2], "vals": [4, 2, 3, 1, 6],
          "funcs": ["cummin", "cumsum"]}),
        ("even a one-item cumsum list is affected", True,
         {"keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2],
          "funcs": ["cumsum"]}),
        ("scalar sum+max legitimately produce group rows", False,
         {"keys": [1, 1, 2, 2], "vals": [3, 1, 5, 2],
          "funcs": ["sum", "max"]}),
        ("scalar max+sum, unequal group sizes", False,
         {"keys": [1, 1, 1, 2, 2], "vals": [2, 4, 1, 5, 3],
          "funcs": ["max", "sum"]}),
        ("one scalar sum in a list", False,
         {"keys": [1, 1, 2, 2, 2], "vals": [4, 2, 3, 1, 6],
          "funcs": ["sum"]}),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({"k": p["keys"], "v": p["vals"]})
    result = df.groupby("k").agg({"v": p["funcs"]})
    return [[float(x) for x in row] for row in result.to_numpy().tolist()]


def expected(p):
    # pandas documents these as "Cumulative sum for each group", "Cumulative
    # max for each group", and "Cumulative min for each group". A cumulative
    # operation evaluates every successive prefix, so it returns one value per
    # input row in original row order. Scalar aggregations instead return one
    # row per group; groupby's default sort=True orders those rows by key.
    keys, vals, funcs = p["keys"], p["vals"], p["funcs"]

    if funcs[0] in ("cumsum", "cummax", "cummin"):
        out = []
        for i, key in enumerate(keys):
            prefix = [vals[j] for j in range(i + 1) if keys[j] == key]
            row = []
            for func in funcs:
                if func == "cumsum":
                    row.append(sum(prefix))
                elif func == "cummax":
                    row.append(max(prefix))
                else:
                    row.append(min(prefix))
            out.append(row)
        return out

    out = []
    for key in sorted(set(keys)):
        group = [v for k, v in zip(keys, vals) if k == key]
        row = []
        for func in funcs:
            if func == "sum":
                row.append(sum(group))
            elif func == "max":
                row.append(max(group))
            else:
                row.append(min(group))
        out.append(row)
    return out
