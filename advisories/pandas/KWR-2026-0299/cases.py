"""Nullable floating-point rank must order tiny distinct values instead of tying them."""


def cases():
    values = [5.4954145e29, -9.791984e-21, 9.3715776e-26, None, 1.8790257e-28]
    return [
        ("Float64 tiny distinct values", True, {"dtype": "Float64", "values": values}),
        ("Float32 tiny distinct values", True, {"dtype": "Float32", "values": values}),
        (
            "Float64 tiny values in another order",
            True,
            {
                "dtype": "Float64",
                "values": [9.3715776e-26, None, 1.8790257e-28, 5.4954145e29, -9.791984e-21],
            },
        ),
        ("native float64 does not use the masked path", False, {"dtype": "float64", "values": values}),
        (
            "same ordering without tiny magnitudes",
            False,
            {
                "dtype": "Float64",
                "values": [5.4954145e57, -9.791984e7, 937.15776, None, 1.8790257],
            },
        ),
        (
            "tiny values that really are tied",
            False,
            {
                "dtype": "Float64",
                "values": [5.4954145e29, 1.8790257e-28, None, 1.8790257e-28, 1.8790257e-28],
            },
        ),
    ]


def observed(p):
    import pandas as pd

    ranked = pd.Series(p["values"], dtype=p["dtype"]).rank(method="min")
    values = ranked.tolist()
    missing = ranked.isna().tolist()
    return [
        None if is_missing else float(value)
        for value, is_missing in zip(values, missing)
    ]


def expected(p):
    # The rank documentation defines method="min" as the "lowest rank in the
    # group". Sort non-missing values ascending, assign 1-based positions, and
    # leave missing entries missing. These values remain distinct and retain
    # the same ordering when pandas narrows them to Float32.
    indexed = sorted(
        [(value, i) for i, value in enumerate(p["values"]) if value is not None],
        key=lambda pair: pair[0],
    )
    result = [None] * len(p["values"])
    start = 0
    while start < len(indexed):
        stop = start + 1
        while stop < len(indexed) and indexed[stop][0] == indexed[start][0]:
            stop += 1
        for _, i in indexed[start:stop]:
            result[i] = float(start + 1)
        start = stop
    return result
