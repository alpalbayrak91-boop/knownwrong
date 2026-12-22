"""scipy.stats.zipf.pmf uses overflowing int32 powers when a and k are int32."""


def cases():
    return [
        ("int32 a and k: 11**9 overflows int32", True,
         {"a": 9, "k": [11], "a_dtype": "int32", "k_dtype": "int32"}),
        ("int32 a and k: 12**9 overflows int32", True,
         {"a": 9, "k": [12], "a_dtype": "int32", "k_dtype": "int32"}),
        ("int32 a and k: 13**9 overflows int32", True,
         {"a": 9, "k": [13], "a_dtype": "int32", "k_dtype": "int32"}),
        ("same dtypes but 10**9 fits in int32", False,
         {"a": 9, "k": [10], "a_dtype": "int32", "k_dtype": "int32"}),
        ("float a prevents integer overflow", False,
         {"a": 9, "k": [11], "a_dtype": "float64", "k_dtype": "int32"}),
        ("float k prevents integer overflow", False,
         {"a": 9, "k": [11], "a_dtype": "int32", "k_dtype": "float64"}),
        ("int64 k represents 11**9 exactly", False,
         {"a": 9, "k": [11], "a_dtype": "int32", "k_dtype": "int64"}),
    ]


def observed(p):
    import numpy as np
    from scipy.stats import zipf
    a = np.asarray(p["a"], dtype=p["a_dtype"])
    k = np.asarray(p["k"], dtype=p["k_dtype"])
    return [float(value) for value in np.asarray(zipf.pmf(k, a)).ravel()]


def expected(p):
    # The documented Zipf pmf is k**(-a) / zeta(a) for k = 1, 2, ... and a > 1.
    # Here a=9. Truncating zeta's sum at 1000 leaves a tail bounded by
    # integral_{1000}^infinity x**(-a) dx = 1000**(1-a)/(a-1) < 1.3e-25,
    # far below the accuracy needed for these comparisons.
    a = p["a"]
    zeta = sum(n ** (-a) for n in range(1, 1001))
    return [k ** (-a) / zeta for k in p["k"]]
