import random

INT_DTYPES = ("int8", "int16", "int32", "int64")
FLOAT_DTYPES = ("float32", "float64")


def sample(rng: random.Random):
    n = rng.choice([2, 3, 4])
    nin = rng.choice([1, 2])
    col = rng.randrange(nin)
    A = [[rng.randint(-5, 5) for _ in range(n)] for _ in range(n)]
    B = [[rng.randint(-3, 3) for _ in range(nin)] for _ in range(n)]
    C = [[rng.randint(-3, 3) for _ in range(n)]]
    D = [[rng.randint(-3, 3) for _ in range(nin)]]
    if rng.random() < 0.55:
        if rng.random() < 0.5:
            d = rng.choice(INT_DTYPES)
            dts = (d, d, d, d)
        else:
            dts = tuple(rng.choice(INT_DTYPES) for _ in range(4))
    else:
        dts = [rng.choice(INT_DTYPES) for _ in range(4)]
        k = rng.randrange(4)
        dts[k] = rng.choice(FLOAT_DTYPES)
        if rng.random() < 0.4:
            dts = [rng.choice(FLOAT_DTYPES) for _ in range(4)]
        dts = tuple(dts)
    return {
        "A": A, "B": B, "C": C, "D": D, "input": col,
        "dtype_A": dts[0], "dtype_B": dts[1], "dtype_C": dts[2], "dtype_D": dts[3],
    }


def applies(p):
    dts = (
        p.get("dtype_A", p.get("dtype", "int64")),
        p.get("dtype_B", p.get("dtype", "int64")),
        p.get("dtype_C", p.get("dtype", "int64")),
        p.get("dtype_D", p.get("dtype", "int64")),
    )
    return all(d in INT_DTYPES for d in dts)


def workaround(p):
    import numpy as np
    from scipy.signal import ss2tf

    A = np.asarray(p["A"], dtype=float)
    B = np.asarray(p["B"], dtype=float)
    C = np.asarray(p["C"], dtype=float)
    D = np.asarray(p["D"], dtype=float)
    num, _ = ss2tf(A, B, C, D, input=p.get("input", 0))
    return [float(v) for v in num.ravel()]
