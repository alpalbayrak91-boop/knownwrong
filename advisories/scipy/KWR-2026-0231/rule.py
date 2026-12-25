import random


BITS = {"int32": 32, "int64": 64, "pyint": 64}


def sample(rng: random.Random):
    dist = rng.choice(["zipf", "zipfian"])
    frozen = rng.random() < 0.3
    dtype_pair = rng.choice([
        ("int32", "int32"),
        ("int32", "int32"),
        ("int64", "int64"),
        ("pyint", "pyint"),
        ("int32", "int64"),
        ("int64", "int32"),
        ("float64", "int32"),
        ("int32", "float64"),
    ])
    a_dtype, k_dtype = dtype_pair
    bits = max(BITS.get(a_dtype, 64), BITS.get(k_dtype, 64))
    mod = 1 << bits
    if rng.random() < 0.12 and a_dtype in BITS and k_dtype in BITS:
        # Boundary power-of-two overflow: 2**(bits-1) overflows signed int without wrapping to 0
        a = bits - 1
        k_vals = [2]
    elif a_dtype == "int32" and k_dtype == "int32":
        a = rng.randint(5, 10)
        lo, hi = 5, 30
        k_vals = []
        for _ in range(rng.randint(1, 3)):
            kv = rng.randint(lo, hi)
            while (kv ** a) % mod == 0:
                kv = rng.randint(lo, hi)
            k_vals.append(kv)
    else:
        a = rng.randint(6, 11)
        lo, hi = 15, 120
        k_vals = []
        for _ in range(rng.randint(1, 3)):
            kv = rng.randint(lo, hi)
            while (kv ** a) % mod == 0:
                kv = rng.randint(lo, hi)
            k_vals.append(kv)
    n = (max(k_vals) + rng.randint(5, 30)) if dist == "zipfian" else None
    return {
        "dist": dist,
        "a": a,
        "k": k_vals,
        "n": n,
        "a_dtype": a_dtype,
        "k_dtype": k_dtype,
        "frozen": frozen,
    }


def applies(p):
    if p["a_dtype"] not in BITS or p["k_dtype"] not in BITS:
        return False
    bits = max(BITS[p["a_dtype"]], BITS[p["k_dtype"]])
    limit = (1 << (bits - 1)) - 1
    mod = 1 << bits
    a = p["a"]
    return any(kv ** a > limit and (kv ** a) % mod != 0 for kv in p["k"])


def workaround(p):
    import numpy as np
    from scipy import stats

    d = stats.zipf if p["dist"] == "zipf" else stats.zipfian
    a = float(p["a"])
    k = np.asarray(p["k"], dtype=np.float64)
    if p.get("frozen", False):
        obj = d(a) if p["dist"] == "zipf" else d(a, p["n"])
        res = obj.pmf(k)
    else:
        res = d.pmf(k, a) if p["dist"] == "zipf" else d.pmf(k, a, p["n"])
    return [float(v) for v in np.asarray(res).ravel()]
