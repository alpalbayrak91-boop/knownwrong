import random


def sample(rng: random.Random):
    api = rng.choice(["series", "dataframe"])
    method = rng.choice(["kurt", "kurtosis", "skew"])
    dtype = rng.choice(["float64", "Float64", "float64"])
    n = rng.randint(4, 15)
    scale = rng.choice([1e-8, 1e-6, 1e-5, 1e-4, 1e-3, 1.0])
    shift = rng.choice([0.0, 0.0, 1.0])
    # Asymmetric non-constant pattern so neither kurt nor skew is accidentally 0
    pattern = rng.choice(["spike", "skewed", "random_asym"])
    if pattern == "spike":
        raw = [0.0] * (n - 2) + [-1.0, 2.0]
    elif pattern == "skewed":
        raw = [0.0] * (n - 3) + [-1.0, 0.5, 3.0]
    else:
        raw = [rng.choice([-2.0, 0.0, 0.0, 1.0, 4.0]) for _ in range(n)]
        if len(set(raw)) < 2:
            raw[-1] += 3.0
    values = [shift + v * scale for v in raw]
    if rng.random() < 0.2:
        values.append(None)
    return {"api": api, "method": method, "dtype": dtype, "values": values}


def applies(p):
    x = [float(v) for v in p["values"] if v is not None]
    n = len(x)
    method = p["method"]
    if method == "skew":
        if n < 3:
            return False
        mean = sum(x) / n
        m2 = sum((v - mean) ** 2 for v in x)
        m3 = sum((v - mean) ** 3 for v in x)
        if m2 == 0.0 or abs(m3) < 1e-12 * (m2 ** 1.5):
            return False
        return m2 < 1e-14 or abs(m3) < 1e-14
    if n < 4:
        return False
    mean = sum(x) / n
    m2 = sum((v - mean) ** 2 for v in x)
    if m2 == 0.0:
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
        return float(getattr(rescaled, method)())
    return float(getattr(pd.DataFrame({"a": rescaled}), method)().iloc[0])
