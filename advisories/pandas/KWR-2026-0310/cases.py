"""Grouped resampling with on=date_col misaligns values on Series/dict aggregations
when date_col is not globally sorted in non-decreasing order (GH#33548)."""


def cases():
    return [
        ("reported example, dict agg mean, unsorted dates", True, {
            "cat": ["cat_1", "cat_1", "cat_2", "cat_1", "cat_2", "cat_1", "cat_2", "cat_1"],
            "num": [5.0, 20.0, 22.0, 3.0, 4.0, 30.0, 10.0, 50.0],
            "date": ["2019-02-01", "2019-01-03", "2019-03-11", "2019-02-02",
                     "2019-02-02", "2019-01-04", "2019-03-11", "2019-03-12"],
            "on": True,
            "api": "dict_agg",
            "func": "mean",
            "freq": "MS",
        }),
        ("column-selected mean, unsorted dates", True, {
            "cat": ["a", "a", "b", "b"],
            "num": [1.0, 3.0, 5.0, 7.0],
            "date": ["2020-01-15", "2020-02-15", "2020-01-15", "2020-02-15"],
            "on": True,
            "api": "col_method",
            "func": "mean",
            "freq": "MS",
        }),
        ("single group, dict agg sum, unsorted dates", True, {
            "cat": ["a", "a", "a"],
            "num": [10.0, 20.0, 30.0],
            "date": ["2021-02-01", "2021-01-01", "2021-03-01"],
            "on": True,
            "api": "dict_agg",
            "func": "sum",
            "freq": "MS",
        }),
        ("two groups globally sorted by date", False, {
            "cat": ["a", "b", "a", "b"],
            "num": [1.0, 5.0, 3.0, 7.0],
            "date": ["2020-01-15", "2020-01-15", "2020-02-15", "2020-02-15"],
            "on": True,
            "api": "dict_agg",
            "func": "mean",
            "freq": "MS",
        }),
        ("DatetimeIndex instead of on= column", False, {
            "cat": ["a", "a", "b", "b"],
            "num": [1.0, 3.0, 5.0, 7.0],
            "date": ["2020-01-15", "2020-02-15", "2020-01-15", "2020-02-15"],
            "on": False,
            "api": "dict_agg",
            "func": "mean",
            "freq": "MS",
        }),
        ("DataFrame-level .mean() with on=", False, {
            "cat": ["a", "a", "b", "b"],
            "num": [1.0, 3.0, 5.0, 7.0],
            "date": ["2020-01-15", "2020-02-15", "2020-01-15", "2020-02-15"],
            "on": True,
            "api": "df_method",
            "func": "mean",
            "freq": "MS",
        }),
    ]


def _run_api(df, p):
    if p["on"]:
        rs = df.groupby("cat").resample(p["freq"], on="date")
    else:
        rs = df.set_index("date").groupby("cat").resample(p["freq"])
    api, func = p["api"], p["func"]
    if api == "dict_agg":
        out = rs.agg({"num": func})["num"]
    elif api == "col_method":
        out = getattr(rs["num"], func)()
    elif api == "col_agg":
        out = rs["num"].agg(func)
    else:
        out = getattr(rs, func)()["num"]
    return [
        [str(key[0]), key[1].strftime("%Y-%m"), None if v != v else float(v)]
        for key, v in out.items()
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({
        "cat": p["cat"],
        "num": p["num"],
        "date": pd.to_datetime(p["date"]),
    })
    return _run_api(df, p)


def _agg(vals, func):
    if func == "count":
        return float(len(vals))
    if not vals:
        return None
    if func == "sum":
        return float(sum(vals))
    if func == "mean":
        return float(sum(vals) / len(vals))
    if func == "min":
        return float(min(vals))
    if func == "max":
        return float(max(vals))
    if func == "first":
        return float(vals[0])
    if func == "last":
        return float(vals[-1])
    if func == "median":
        s = sorted(vals)
        n = len(s)
        return float(s[n // 2] if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2)
    raise ValueError(func)


def expected(p):
    # Each group's monthly bins run from its first through last month; empty
    # interior bins yield 0.0 for sum/count and None for other aggregations.
    values = {}
    group_months = {}
    for cat, num, date in zip(p["cat"], p["num"], p["date"]):
        year, month = (int(part) for part in date.split("-")[:2])
        month_id = year * 12 + month - 1
        values.setdefault((cat, month_id), []).append(num)
        group_months.setdefault(cat, []).append(month_id)

    result = []
    for cat in sorted(group_months):
        first = min(group_months[cat])
        last = max(group_months[cat])
        for month_id in range(first, last + 1):
            year, month0 = divmod(month_id, 12)
            label = "{:04d}-{:02d}".format(year, month0 + 1)
            vals = values.get((cat, month_id), [])
            if not vals and p["func"] == "sum":
                val = 0.0
            elif not vals and p["func"] == "count":
                val = 0.0
            else:
                val = _agg(vals, p["func"])
            result.append([cat, label, val])
    return result


def same(a, b):
    # Allow 1e-9 relative tolerance for float rounding in mean/sum/median.
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if row_a[:2] != row_b[:2]:
            return False
        x, y = row_a[2], row_b[2]
        if x is None or y is None:
            if x != y:
                return False
        elif abs(x - y) > 1e-9 * max(1.0, abs(y)):
            return False
    return True
