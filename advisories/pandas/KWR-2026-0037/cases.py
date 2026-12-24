"""pandas kurt()/kurtosis()/skew() return 0.0 for low-variance data due to a fixed 1e-14 cutoff."""
from fractions import Fraction


def cases():
    low_k = [0.0] * 28 + [-1e-7, 1e-7]
    ok_k = [0.0] * 28 + [-1e-3, 1e-3]
    low_s = [0.0] * 10 + [-1e-5, 2e-5]
    ok_s = [0.0] * 10 + [-1e-2, 2e-2]
    return [
        ("Series.kurt tiny m2, 30 points", True,
         {"api": "series", "method": "kurt", "dtype": "float64", "values": low_k}),
        ("DataFrame.kurtosis shifted mean", True,
         {"api": "dataframe", "method": "kurtosis", "dtype": "float64",
          "values": [1.0] * 28 + [1.0 - 1e-7, 1.0 + 1e-7]}),
        ("Series.skew tiny m3 with m2 above 1e-14", True,
         {"api": "series", "method": "skew", "dtype": "float64", "values": low_s}),
        ("DataFrame.skew Float64 tiny m3", True,
         {"api": "dataframe", "method": "skew", "dtype": "Float64", "values": low_s}),
        ("Series.kurt above 1e-14 cutoff", False,
         {"api": "series", "method": "kurt", "dtype": "float64", "values": ok_k}),
        ("Series.skew above 1e-14 cutoff", False,
         {"api": "series", "method": "skew", "dtype": "float64", "values": ok_s}),
        ("Series.skew symmetric tiny m2 has true skew 0.0", False,
         {"api": "series", "method": "skew", "dtype": "float64", "values": low_k}),
        ("Series.kurt Float64 fewer than 4 values is NaN", False,
         {"api": "series", "method": "kurt", "dtype": "Float64", "values": [1.0, 2.0, None, 1.0000002]}),
        ("Series.kurt shifted mean, normal scale", False,
         {"api": "series", "method": "kurt", "dtype": "float64",
          "values": [1.0] * 28 + [1.0 - 1e-3, 1.0 + 1e-3]}),
    ]


def observed(p):
    import pandas as pd
    api = p.get("api", "series")
    method = p.get("method", "kurt")
    dtype = p.get("dtype", "float64")
    if api == "series":
        v = getattr(pd.Series(p["values"], dtype=dtype), method)()
    elif api == "dataframe":
        v = getattr(pd.DataFrame({"a": pd.Series(p["values"], dtype=dtype)}), method)().iloc[0]
    else:
        raise ValueError(api)
    return float("nan") if pd.isna(v) else float(v)


def expected(p):
    x = [Fraction(float(v)) for v in p["values"] if v is not None]
    n = len(x)
    method = p.get("method", "kurt")
    if method == "skew":
        if n < 3:
            return float("nan")
        fn = Fraction(n)
        mean = sum(x) / fn
        m2 = sum((v - mean) ** 2 for v in x)
        m3 = sum((v - mean) ** 3 for v in x)
        if m2 == 0 or m3 == 0:
            return 0.0
        return (n * (n - 1) ** 0.5 / (n - 2)) * (float(m3) / (float(m2) ** 1.5))
    if n < 4:
        return float("nan")
    fn = Fraction(n)
    mean = sum(x) / fn
    m2 = sum((v - mean) ** 2 for v in x)
    if m2 == 0:
        return 0.0
    m4 = sum((v - mean) ** 4 for v in x)
    s2 = m2 / (fn - 1)
    g2 = (fn * (fn + 1) / ((fn - 1) * (fn - 2) * (fn - 3))) * (m4 / (s2 * s2))
    g2 -= Fraction(3 * (n - 1) ** 2, (n - 2) * (n - 3))
    return float(g2)


def same(a, b):
    # 1e-6 floor absorbs IEEE-754 two-pass cancellation noise near 0.0 on shifted means
    # without masking true nonzero skewness/kurtosis obliterated to 0.0 by the 1e-14 cutoff.
    if a != a and b != b:
        return True
    if a != a or b != b:
        return False
    return abs(a - b) <= max(1e-6, 1e-5 * max(abs(a), abs(b)))
