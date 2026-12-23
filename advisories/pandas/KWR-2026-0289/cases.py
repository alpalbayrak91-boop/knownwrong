"""pandas.DataFrame.rank() misranks float columns containing both +inf and NaN."""


def cases():
    return [
        ("+inf, -inf and NaN together", True,
         {"cols": {"a": [5.0, 4.0, float("nan"), 5.0, 8.0, 5.0,
                         float("inf"), float("nan"), 6.0, float("-inf")]}}),
        ("+inf and NaN without -inf", True,
         {"cols": {"a": [1.0, float("inf"), float("nan"), 3.0, 2.0]}}),
        ("two columns, one with +inf and NaN", True,
         {"cols": {"a": [2.0, float("nan"), float("inf"), 2.0],
                   "b": [1.0, 3.0, 2.0, 1.0]}}),
        ("finite replacement for +inf, NaN retained", False,
         {"cols": {"a": [1.0, 4.0, float("nan"), 3.0, 2.0]}}),
        ("-inf instead of +inf, NaN retained", False,
         {"cols": {"a": [1.0, float("-inf"), float("nan"), 3.0, 2.0]}}),
        ("all finite floats with ties", False,
         {"cols": {"a": [5.0, 4.0, 3.0, 5.0, 8.0, 5.0, 2.0, 1.0, 6.0, 6.0]}}),
    ]


def expected(p):
    # Documented rule: "equal values are assigned a rank that is the average of
    # the ranks of those values", and na_option="keep" means "leave NaN values
    # as NaN". Columns are ranked independently. Infinity is not missing:
    # -inf sorts before every finite value and +inf after every finite value.
    out = {}
    for name, values in p["cols"].items():
        present = [v for v in values if v == v]  # exclude NaN, retain infinities
        ranks = []
        for v in values:
            if v != v:
                ranks.append(None)
                continue
            less = sum(1 for u in present if u < v)
            equal = sum(1 for u in present if u == v)
            ranks.append(less + (equal + 1) / 2.0)
        out[name] = ranks
    return out


def observed(p):
    import pandas as pd
    ranked = pd.DataFrame(p["cols"]).rank()
    return {
        c: [None if v != v else float(v) for v in ranked[c].tolist()]
        for c in ranked.columns
    }


def same(a, b):
    if set(a) != set(b):
        return False
    for k in a:
        if len(a[k]) != len(b[k]):
            return False
        for x, y in zip(a[k], b[k]):
            if x is None or y is None:
                if x is not y:
                    return False
            elif abs(x - y) > 1e-9 * max(1.0, abs(x), abs(y)):
                return False
    return True
