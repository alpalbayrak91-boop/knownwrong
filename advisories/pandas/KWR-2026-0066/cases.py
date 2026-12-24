"""pandas kurt()/kurtosis()/skew() return 0.0 (or -3.0 in windows) instead of NaN for constant data."""


def cases():
    return [
        ("Series.kurt constant n=5", True,
         {"api": "series", "method": "kurt", "dtype": "float64", "values": [5.0] * 5}),
        ("DataFrame.skew constant n=3", True,
         {"api": "dataframe", "method": "skew", "dtype": "float64", "values": [-2.5] * 3}),
        ("GroupBy.skew constant n=4", True,
         {"api": "groupby", "method": "skew", "dtype": "int64", "values": [7, 7, 7, 7]}),
        ("Rolling.kurt constant n=5", True,
         {"api": "rolling", "method": "kurt", "dtype": "float64", "values": [0.0] * 5}),
        ("Expanding.skew constant n=4", True,
         {"api": "expanding", "method": "skew", "dtype": "float64", "values": [1.0] * 4}),
        ("Series.kurt ordinary spread", False,
         {"api": "series", "method": "kurt", "dtype": "float64", "values": [1.0, 2.0, 3.0, 4.0, 10.0]}),
        ("Series.kurt constant n=3 is already NaN", False,
         {"api": "series", "method": "kurt", "dtype": "float64", "values": [5.0, 5.0, 5.0]}),
        ("Series.skew constant n=2 is already NaN", False,
         {"api": "series", "method": "skew", "dtype": "float64", "values": [5.0, 5.0]}),
        ("Rolling.kurt non-constant spread", False,
         {"api": "rolling", "method": "kurt", "dtype": "float64", "values": [1.0, 2.0, 3.0, 4.0, 10.0]}),
    ]


def observed(p):
    import pandas as pd
    api = p.get("api", "series")
    method = p.get("method", "kurt")
    dtype = p.get("dtype", "float64")
    s = pd.Series(p["values"], dtype=dtype)
    if api == "series":
        v = getattr(s, method)()
    elif api == "dataframe":
        v = getattr(pd.DataFrame({"a": s}), method)().iloc[0]
    elif api == "groupby":
        df = pd.DataFrame({"g": [0] * len(s), "a": s})
        v = getattr(df.groupby("g")["a"], method)().iloc[0]
    elif api == "rolling":
        v = getattr(s.rolling(len(s)), method)().iloc[-1]
    elif api == "expanding":
        v = getattr(s.expanding(len(s)), method)().iloc[-1]
    else:
        raise ValueError(api)
    return float("nan") if pd.isna(v) else float(v)


def expected(p):
    xs = [float(v) for v in p["values"] if v is not None]
    n = len(xs)
    method = p.get("method", "kurt")
    if method == "skew":
        if n < 3:
            return float("nan")
        mean = sum(xs) / n
        m2 = sum((x - mean) ** 2 for x in xs)
        if m2 == 0.0:
            return float("nan")
        m3 = sum((x - mean) ** 3 for x in xs)
        return (n * (n - 1) ** 0.5 / (n - 2)) * (m3 / (m2 ** 1.5))
    if n < 4:
        return float("nan")
    mean = sum(xs) / n
    m2 = sum((x - mean) ** 2 for x in xs)
    if m2 == 0.0:
        return float("nan")
    m4 = sum((x - mean) ** 4 for x in xs)
    s2 = m2 / (n - 1)
    g2 = (n * (n + 1) / ((n - 1) * (n - 2) * (n - 3))) * (m4 / (s2 * s2))
    g2 -= 3 * (n - 1) ** 2 / ((n - 2) * (n - 3))
    return g2


def same(a, b):
    if a != a and b != b:
        return True
    if a != a or b != b:
        return False
    return abs(a - b) <= 1e-6 * max(1.0, abs(a), abs(b))
