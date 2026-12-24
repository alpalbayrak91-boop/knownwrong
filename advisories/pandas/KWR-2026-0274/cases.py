"""pandas mean() on object-dtype numeric strings concatenates them before dividing by count."""


def cases():
    return [
        ("Series.mean of two digit strings", True,
         {"api": "series", "values": ["1", "2"], "dtype": "object"}),
        ("DataFrame.mean of three multi-digit strings", True,
         {"api": "dataframe", "values": ["10", "20", "30"], "dtype": "object"}),
        ("GroupBy.mean of signed and digit strings", True,
         {"api": "groupby", "values": ["-1", "2"], "dtype": "object"}),
        ("Series.mean of decimal zero and digit string", True,
         {"api": "series", "values": ["0.0", "2"], "dtype": "object"}),
        ("Series.mean of negative zero and digit string", True,
         {"api": "series", "values": ["-0", "4"], "dtype": "object"}),
        ("Series.mean of int and decimal string", True,
         {"api": "series", "values": ["1", "2.5"], "dtype": "object"}),
        ("object-dtype integers are summed numerically", False,
         {"api": "series", "values": [1, 2], "dtype": "object"}),
        ("object-dtype floats are summed numerically", False,
         {"api": "dataframe", "values": [1.5, 2.5], "dtype": "object"}),
        ("digit strings parsed as float64", False,
         {"api": "series", "values": ["1", "2"], "dtype": "float64"}),
        ("GroupBy.mean with float64 dtype", False,
         {"api": "groupby", "values": ["10", "20", "30"], "dtype": "float64"}),
    ]


def observed(p):
    import pandas as pd
    api = p.get("api", "series")
    s = pd.Series(p["values"], dtype=p["dtype"])
    if api == "series":
        return float(s.mean())
    if api == "dataframe":
        return float(pd.DataFrame({"a": s}).mean().iloc[0])
    if api == "groupby":
        df = pd.DataFrame({"g": [0] * len(s), "a": s})
        return float(df.groupby("g")["a"].mean().iloc[0])
    raise ValueError(api)


def expected(p):
    values = [float(value) for value in p["values"]]
    return sum(values) / len(values)
