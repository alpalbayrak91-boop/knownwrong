import random


def sample(rng: random.Random):
    fn = rng.choice(["cov", "corrcoef"])
    dtype = rng.choice(["float64", "float32", "int64"])
    rowvar = rng.choice([False, False, True])
    ndim = rng.choice([2, 2, 2, 1])
    if ndim == 1:
        k = rng.randint(2, 5)
        data = [float(rng.randint(-5, 5)) if dtype == "int64" else round(rng.uniform(-5, 5), 2) for _ in range(k)]
    else:
        rows = rng.choice([1, 1, 2, 3])
        cols = rng.choice([1, 2, 3, 4])
        if fn == "cov" and rng.random() < 0.15:
            val = float(rng.randint(-5, 5))
            data = [[val] * cols for _ in range(rows)]
        else:
            data = [
                [float(rng.randint(-5, 5)) if dtype == "int64" else round(rng.uniform(-5, 5), 2) for _ in range(cols)]
                for _ in range(rows)
            ]
            # Constant 1-row corrcoef(rowvar=False) emits RuntimeWarning (not silent); avoid drawing it.
            if fn == "corrcoef" and rows == 1 and cols > 1 and not rowvar and len(set(data[0])) == 1:
                data[0][-1] += 1.0
    bias = rng.choice([False, True]) if fn == "cov" else False
    ddof = rng.choice([None, 0, 1]) if fn == "cov" else None
    return {"fn": fn, "data": data, "dtype": dtype, "rowvar": rowvar, "bias": bias, "ddof": ddof}


def applies(p):
    data = p["data"]
    if p["rowvar"] is not False:
        return False
    if not data or not isinstance(data[0], list):
        return False
    if len(data) != 1 or len(data[0]) <= 1:
        return False
    if p["fn"] == "corrcoef" and len(set(data[0])) == 1:
        return False
    return True


def workaround(p):
    import numpy as np

    x = np.array(p["data"], dtype=p["dtype"])
    if x.ndim == 2 and not p["rowvar"]:
        x = x.T
        rowvar = True
    else:
        rowvar = p["rowvar"]
    if p["fn"] == "corrcoef":
        return np.corrcoef(x, rowvar=rowvar).tolist()
    kwargs = {"rowvar": rowvar, "bias": p["bias"]}
    if p["ddof"] is not None:
        kwargs["ddof"] = p["ddof"]
    return np.cov(x, **kwargs).tolist()
