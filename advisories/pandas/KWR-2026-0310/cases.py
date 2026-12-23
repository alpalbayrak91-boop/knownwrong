"""Grouped monthly resampling with dict mean aggregation can misalign groups and bins."""


def cases():
    return [
        # The reported pattern: cat_1 spans three months and cat_2 spans two.
        ("reported example, two multi-month groups", True, {
            "cat": ["cat_1", "cat_1", "cat_2", "cat_1",
                    "cat_2", "cat_1", "cat_2", "cat_1"],
            "num": [5.0, 20.0, 22.0, 3.0, 4.0, 30.0, 10.0, 50.0],
            "date": ["2019-02-01", "2019-01-03", "2019-03-11", "2019-02-02",
                     "2019-02-02", "2019-01-04", "2019-03-11", "2019-03-12"],
        }),
        # Both groups have two monthly output bins.
        ("both groups span the same two months", True, {
            "cat": ["a", "a", "b", "b"],
            "num": [1.0, 3.0, 5.0, 7.0],
            "date": ["2020-01-15", "2020-02-15",
                     "2020-01-15", "2020-02-15"],
        }),
        # Both groups have multiple bins; group a also has an empty interior month.
        ("multi-month groups with an interior empty bin", True, {
            "cat": ["a", "a", "b", "b", "b"],
            "num": [1.0, 2.0, 3.0, 4.0, 5.0],
            "date": ["2021-01-01", "2021-03-01", "2021-01-02",
                     "2021-02-01", "2021-02-02"],
        }),
        # Near miss: only group a has multiple output bins; b has one.
        ("only one group spans multiple months", False, {
            "cat": ["a", "a", "a", "b"],
            "num": [1.0, 3.0, 10.0, 5.0],
            "date": ["2022-01-01", "2022-02-01",
                     "2022-02-02", "2022-02-01"],
        }),
        # Near miss: b has two rows but still only one monthly output bin.
        ("second group has two rows in one month", False, {
            "cat": ["a", "a", "b", "b"],
            "num": [2.0, 4.0, 6.0, 8.0],
            "date": ["2023-01-01", "2023-02-01",
                     "2023-02-02", "2023-02-03"],
        }),
        # Near miss: multiple monthly bins, but only one group.
        ("single group spanning three months", False, {
            "cat": ["a", "a", "a"],
            "num": [2.0, 4.0, 6.0],
            "date": ["2024-01-01", "2024-02-01", "2024-03-01"],
        }),
    ]


def observed(p):
    import pandas as pd

    df = pd.DataFrame({
        "cat": p["cat"],
        "num": p["num"],
        "date": pd.to_datetime(p["date"]),
    })
    # "MS" (month start) is accepted by both pandas 1.1 and pandas 3.x.
    out = df.groupby("cat").resample("MS", on="date").agg({"num": "mean"})
    return [
        [str(key[0]), key[1].strftime("%Y-%m"), float(value)]
        for key, value in out["num"].items()
    ]


def expected(p):
    # The issue states the rule: "The output from using_mean is correct and should
    # be equal to the output from using_agg". Each value is therefore the arithmetic
    # mean of that group's rows in that calendar month. A group's resampling range
    # runs from its first through its last month; an empty interior bin is NaN.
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
            vals = values.get((cat, month_id))
            mean = sum(vals) / len(vals) if vals else float("nan")
            result.append([cat, label, mean])
    return result


def same(a, b):
    if len(a) != len(b):
        return False
    for row_a, row_b in zip(a, b):
        if row_a[:2] != row_b[:2]:
            return False
        x, y = row_a[2], row_b[2]
        if x != x or y != y:  # at least one NaN
            if not (x != x and y != y):
                return False
        elif abs(x - y) > 1e-9 * max(1.0, abs(y)):
            return False
    return True
