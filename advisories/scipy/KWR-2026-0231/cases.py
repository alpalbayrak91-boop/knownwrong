"""scipy.stats.zipf.pmf and zipfian.pmf overflow integer k**a when both k and a are signed integers."""


def cases():
    return [
        ("zipf int32: 11**9 overflows int32", True,
         {"dist": "zipf", "a": 9, "k": [11], "n": None, "a_dtype": "int32", "k_dtype": "int32", "frozen": False}),
        ("zipfian int32: 12**9 overflows int32", True,
         {"dist": "zipfian", "a": 9, "k": [12], "n": 25, "a_dtype": "int32", "k_dtype": "int32", "frozen": False}),
        ("zipf pyint/int64: 100**10 overflows int64", True,
         {"dist": "zipf", "a": 10, "k": [100], "n": None, "a_dtype": "pyint", "k_dtype": "pyint", "frozen": False}),
        ("zipfian frozen int64: 100**10 overflows int64", True,
         {"dist": "zipfian", "a": 10, "k": [100], "n": 200, "a_dtype": "int64", "k_dtype": "int64", "frozen": True}),
        ("zipf int32: 10**9 fits in int32", False,
         {"dist": "zipf", "a": 9, "k": [10], "n": None, "a_dtype": "int32", "k_dtype": "int32", "frozen": False}),
        ("zipf float64 a prevents overflow", False,
         {"dist": "zipf", "a": 9, "k": [11], "n": None, "a_dtype": "float64", "k_dtype": "int32", "frozen": False}),
        ("zipfian float64 k prevents overflow", False,
         {"dist": "zipfian", "a": 9, "k": [11], "n": 25, "a_dtype": "int32", "k_dtype": "float64", "frozen": False}),
        ("zipf int64 k represents 11**9 exactly", False,
         {"dist": "zipf", "a": 9, "k": [11], "n": None, "a_dtype": "int32", "k_dtype": "int64", "frozen": False}),
    ]


def observed(p):
    import numpy as np
    from scipy import stats

    d = stats.zipf if p["dist"] == "zipf" else stats.zipfian
    a = p["a"] if p["a_dtype"] == "pyint" else np.asarray(p["a"], dtype=p["a_dtype"])
    k = p["k"][0] if (p["k_dtype"] == "pyint" and len(p["k"]) == 1) else (
        p["k"] if p["k_dtype"] == "pyint" else np.asarray(p["k"], dtype=p["k_dtype"])
    )
    if p.get("frozen", False):
        obj = d(a) if p["dist"] == "zipf" else d(a, p["n"])
        res = obj.pmf(k)
    else:
        res = d.pmf(k, a) if p["dist"] == "zipf" else d.pmf(k, a, p["n"])
    return [float(v) for v in np.asarray(res).ravel()]


def expected(p):
    # Zipf pmf is k**(-a) / zeta(a) (a >= 5 gives tail < 2.5e-13 at 1000 terms);
    # Zipfian pmf is k**(-a) / sum_{m=1..n} m**(-a), exact for finite n.
    a = p["a"]
    if p["dist"] == "zipf":
        denom = sum(m ** (-a) for m in range(1, 1001))
    else:
        denom = sum(m ** (-a) for m in range(1, p["n"] + 1))
    return [(kv ** (-a)) / denom for kv in p["k"]]
