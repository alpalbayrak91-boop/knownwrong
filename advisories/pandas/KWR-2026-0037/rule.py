from fractions import Fraction
import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe"])
    method = rng.choice(["kurt", "kurtosis", "skew"])
    dtype = rng.choice(["float64", "Float64"])
    pattern = rng.choice([
        "spike_asym",
        "spike_sym",
        "skewed",
        "normal_sym",
        "random_asym",
        "normal_asym",
        "short",
    ])
    shift = rng.choice([0.0, 1.0, -2.5, 25.0])
    scale = rng.choice([1e-7, 1e-6, 1e-5, 1e-3, 1.0]) if shift != 0.0 else rng.choice([1e-9, 1e-8, 1e-7, 1e-6, 1e-5, 1e-3, 1.0])
    n = rng.randint(4, 18) if pattern != "short" else rng.randint(2, 3)

    if pattern == "spike_asym":
        raw = [0.0] * (n - 2) + [-1.0, 2.0]
        values = [shift + v * scale for v in raw]
    elif pattern == "spike_sym":
        raw = [0.0] * (n - 2) + [-1.0, 1.0]
        values = [shift + v * scale for v in raw]
    elif pattern == "skewed":
        raw = [0.0] * (n - 3) + [-1.0, 0.5, 3.0]
        values = [shift + v * scale for v in raw]
    elif pattern == "normal_sym":
        half = max(2, n // 2)
        values = [shift - k * 1.0 for k in range(1, half + 1)] + [shift + k * 1.0 for k in range(1, half + 1)]
    elif pattern == "normal_asym":
        raw = [0.0] * (n - 3) + [-1.0, 0.5, 3.0]
        values = [shift + v * rng.choice([0.1, 1.0, 10.0]) for v in raw]
    elif pattern == "random_asym":
        raw = [rng.choice([-2.0, 0.0, 0.0, 1.0, 4.0]) for _ in range(n)]
        if len(set(raw)) < 2:
            raw[-1] += 3.0
        values = [shift + v * scale for v in raw]
    else:
        raw = [-1.0, 0.0, 2.0][:n]
        values = [shift + v * rng.choice([1e-7, 1.0]) for v in raw]

    if rng.random() < 0.3:
        values.insert(rng.randrange(len(values) + 1), None)
    return {"api": api, "method": method, "dtype": dtype, "values": values}


def applies(p):
    fx = [Fraction(float(v)) for v in p["values"] if v is not None]
    n = len(fx)
    if n < 2 or len(set(fx)) <= 1:
        return False
    fn = Fraction(n)
    mean_f = sum(fx) / fn
    m2_f = sum((v - mean_f) ** 2 for v in fx)
    if m2_f == 0:
        return False

    x = [float(v) for v in p["values"] if v is not None]
    mean = sum(x) / n
    m2 = sum((v - mean) ** 2 for v in x)

    method = p["method"]
    if method == "skew":
        if n < 3:
            return False
        m3_f = sum((v - mean_f) ** 3 for v in fx)
        if m3_f == 0:
            return False
        g1 = (n * (n - 1) ** 0.5 / (n - 2)) * (float(m3_f) / (float(m2_f) ** 1.5))
        if abs(g1) <= 1e-6:
            return False
        m3 = sum((v - mean) ** 3 for v in x)
        return m2 <= 1e-14 or abs(m3) <= 1e-14

    if n < 4:
        return False
    m4_f = sum((v - mean_f) ** 4 for v in fx)
    s2_f = m2_f / (fn - 1)
    g2_f = (fn * (fn + 1) / ((fn - 1) * (fn - 2) * (fn - 3))) * (m4_f / (s2_f * s2_f)) - Fraction(3 * (n - 1) ** 2, (n - 2) * (n - 3))
    if abs(float(g2_f)) <= 1e-6:
        return False
    denom = (n - 2) * (n - 3) * (m2 ** 2)
    return denom < 1e-14


def workaround(p):
    import pandas as pd
    api = p.get("api", "series")
    method = p.get("method", "kurt")
    dtype = p.get("dtype", "float64")
    s = pd.Series(p["values"], dtype=dtype)
    d = s - s.mean()
    scale = d.abs().max()
    rescaled = d / scale if pd.notna(scale) and scale > 0 else s
    if api == "series":
        v = getattr(rescaled, method)()
    else:
        v = getattr(pd.DataFrame({"a": rescaled}), method)().iloc[0]
    return float("nan") if pd.isna(v) else float(v)
