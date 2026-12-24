"""Condition and workaround rule for KWR-2026-0243."""

SILENT_FNS = (
    "mse", "rmse", "maxabs", "meanabs", "medianabs",
    "bias", "medianbias", "vare", "stde", "iqr",
)

INT_BOUNDS = {
    "int8": (-128, 127, 8, True),
    "int16": (-32768, 32767, 16, True),
    "int32": (-2147483648, 2147483647, 32, True),
    "int64": (-9223372036854775808, 9223372036854775807, 64, True),
    "uint8": (0, 255, 8, False),
    "uint16": (0, 65535, 16, False),
    "uint32": (0, 4294967295, 32, False),
    "uint64": (0, 18446744073709551615, 64, False),
}


def _common_dtype(d1, d2):
    if d1 == d2:
        return d1
    if d1 not in INT_BOUNDS or d2 not in INT_BOUNDS:
        return "float64"
    _, _, b1, s1 = INT_BOUNDS[d1]
    _, _, b2, s2 = INT_BOUNDS[d2]
    if s1 == s2:
        prefix = "int" if s1 else "uint"
        return f"{prefix}{max(b1, b2)}"
    # Signed + unsigned promotes to a wider signed int if one exists, else float64.
    u_bits = b2 if s1 else b1
    s_bits = b1 if s1 else b2
    if s_bits > u_bits:
        return f"int{s_bits}"
    if u_bits < 64:
        return f"int{u_bits * 2}"
    return "float64"


def _wrapped_signed_sq_mean(a, b, bits):
    mod = 1 << bits
    half = 1 << (bits - 1)
    tot = 0
    for x, y in zip(a, b):
        sq = ((x - y) * (x - y)) % mod
        if sq >= half:
            sq -= mod
        tot += sq
    return tot / len(a)


def sample(rng):
    fn = rng.choice(SILENT_FNS)
    n = rng.randint(4, 10)
    mode = rng.choice(("uint_wrap", "signed_diff_wrap", "sq_wrap", "safe_int", "float"))

    if mode == "float":
        dtype = "float64"
        a = [rng.randint(-100, 100) for _ in range(n)]
        b = [rng.randint(-100, 100) for _ in range(n)]
        return {"fn": fn, "dtype": dtype, "a": a, "b": b}

    if mode == "safe_int":
        dtype = rng.choice(("int8", "int16", "uint8", "uint16"))
        if dtype.startswith("uint"):
            b = [rng.randint(0, 10) for _ in range(n)]
            a = [y + rng.randint(0, 10) for y in b]
        else:
            b = [rng.randint(-5, 5) for _ in range(n)]
            a = [y + rng.randint(-5, 5) for y in b]
        return {"fn": fn, "dtype": dtype, "a": a, "b": b}

    if mode == "uint_wrap":
        dtype = rng.choice(("uint8", "uint16"))
        hi = INT_BOUNDS[dtype][1]
        if fn in ("mse", "rmse"):
            # Square must exceed hi for mse/rmse to wrap on unsigned ints.
            lim = 30 if dtype == "uint8" else 400
            a = [rng.randint(0, min(hi, lim)) for _ in range(n)]
            b = [rng.randint(0, min(hi, lim)) for _ in range(n)]
        else:
            a = [rng.randint(0, 20) for _ in range(n)]
            b = [rng.randint(0, 20) for _ in range(n)]
        return {"fn": fn, "dtype": dtype, "a": a, "b": b}

    if mode == "sq_wrap":
        dtype = rng.choice(("int8", "int16"))
        if dtype == "int8":
            a = [rng.randint(-40, 40) for _ in range(n)]
            b = [rng.randint(-40, 40) for _ in range(n)]
        else:
            a = [rng.randint(-3000, 3000) for _ in range(n)]
            b = [rng.randint(-3000, 3000) for _ in range(n)]
        # Avoid negative wrapped mse for rmse, which emits RuntimeWarning + NaN.
        if fn == "rmse":
            bits = INT_BOUNDS[dtype][2]
            while _wrapped_signed_sq_mean(a, b, bits) < 0:
                a = [rng.randint(-40, 40) if dtype == "int8" else rng.randint(-3000, 3000) for _ in range(n)]
                b = [rng.randint(-40, 40) if dtype == "int8" else rng.randint(-3000, 3000) for _ in range(n)]
        return {"fn": fn, "dtype": dtype, "a": a, "b": b}

    # signed_diff_wrap
    dtype = rng.choice(("int8", "int16"))
    lo, hi, bits, _ = INT_BOUNDS[dtype]
    a = [rng.randint(lo, hi) for _ in range(n)]
    b = [rng.randint(lo, hi) for _ in range(n)]
    if fn == "rmse":
        while _wrapped_signed_sq_mean(a, b, bits) < 0:
            a = [rng.randint(lo, hi) for _ in range(n)]
            b = [rng.randint(lo, hi) for _ in range(n)]
    return {"fn": fn, "dtype": dtype, "a": a, "b": b}


def applies(p):
    dt = _common_dtype(p["dtype"], p.get("dtype2", p["dtype"]))
    if dt not in INT_BOUNDS:
        return False
    lo, hi, _, _ = INT_BOUNDS[dt]
    fn = p["fn"]
    diffs = [x - y for x, y in zip(p["a"], p["b"])]
    if fn in ("mse", "rmse"):
        # Mod 2^k, ((x-y) mod 2^k)**2 == (x-y)**2 mod 2^k, so only d*d > hi wraps.
        return any(d * d > hi for d in diffs)
    if fn in ("maxabs", "meanabs", "medianabs"):
        return any(d < lo or d > hi or abs(d) > hi for d in diffs)
    if any(d < lo or d > hi for d in diffs):
        return True
    if fn == "iqr":
        s = sorted(diffs)
        n = len(s)
        return (s[round((n - 1) * 0.75)] - s[round((n - 1) * 0.25)]) > hi
    return False


def workaround(p):
    import numpy as np
    from statsmodels.tools import eval_measures
    a = np.array(p["a"], dtype=p["dtype"]).astype(np.float64)
    b = np.array(p["b"], dtype=p.get("dtype2", p["dtype"])).astype(np.float64)
    return float(getattr(eval_measures, p["fn"])(a, b))
