"""Condition and workaround rule for KWR-2026-0172."""


def sample(rng):
    seasonal = rng.choice(("add", "mul"))
    init_method = rng.choice(("known", "heuristic"))
    m = rng.choice((3, 4, 5, 6))
    level = round(rng.uniform(8.0, 25.0), 1)
    palindrome = rng.random() < 0.5

    if seasonal == "add":
        if palindrome:
            half = [round(rng.uniform(-4.0, 4.0), 2) for _ in range((m + 1) // 2)]
            init = half + half[: m // 2][::-1]
        else:
            while True:
                init = [round(rng.uniform(-4.0, 4.0), 2) for _ in range(m)]
                # Ensure clearly non-palindromic so reversed states exceed tolerance.
                if max(abs(a - b) for a, b in zip(init, init[::-1])) >= 1.0:
                    break
        # Center additive pattern so heuristic initialization recovers it cleanly.
        mean = sum(init) / m
        init = [round(v - mean, 4) for v in init]
    else:
        if palindrome:
            half = [round(rng.uniform(0.6, 1.4), 2) for _ in range((m + 1) // 2)]
            init = half + half[: m // 2][::-1]
        else:
            while True:
                init = [round(rng.uniform(0.6, 1.4), 2) for _ in range(m)]
                if max(abs(a - b) for a, b in zip(init, init[::-1])) >= 0.25:
                    break
        mean = sum(init) / m
        init = [round(v / mean, 4) for v in init]

    return {
        "seasonal": seasonal,
        "init_method": init_method,
        "method": "smooth",
        "level": level,
        "init": init,
    }


def applies(p):
    if p["init_method"] not in ("known", "heuristic"):
        return False
    init = p["init"]
    if len(init) <= 1:
        return False
    return any(abs(a - b) > 1e-9 for a, b in zip(init, init[::-1]))


def workaround(p):
    import numpy as np
    from statsmodels.tsa.exponential_smoothing.ets import ETSModel

    m = len(p["init"])
    init = np.asarray(p["init"], dtype=float)
    level = float(p["level"])
    cycle = (init + level) if p["seasonal"] == "add" else (init * level)
    endog = np.tile(cycle, 4)

    if p["init_method"] == "known":
        init_level = level
        init_seasonal = init[::-1]
    else:
        base = ETSModel(
            endog, error="add", trend=None, seasonal=p["seasonal"],
            seasonal_periods=m, initialization_method="heuristic",
        )
        init_level = float(base.initial_level)
        init_seasonal = np.asarray(base.initial_seasonal, dtype=float)[::-1]

    model = ETSModel(
        endog, error="add", trend=None, seasonal=p["seasonal"],
        seasonal_periods=m, initialization_method="known",
        initial_level=init_level, initial_seasonal=init_seasonal,
    )
    res = model.smooth([0.0001, 0.0001]) if p.get("method", "smooth") == "smooth" else model.fit(disp=False)
    return [float(v) for v in res.fittedvalues[:m]]
