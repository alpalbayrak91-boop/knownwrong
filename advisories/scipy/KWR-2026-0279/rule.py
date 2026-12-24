import random

SIGNED_INTS = ("int8", "int16", "int32", "int64")
FLOAT_DTYPES = ("float32", "float64")


def sample(rng: random.Random):
    n = rng.choice([1, 2, 3, 4])
    nin = rng.choice([1, 2])
    nout = rng.choice([1, 1, 2])
    col = rng.randrange(nin)

    mode = rng.choice(["uniform_int", "mixed_int_bool", "one_float", "all_float"])
    if mode == "uniform_int":
        d = rng.choice(SIGNED_INTS)
        dts = (d, d, d, d)
    elif mode == "mixed_int_bool":
        pool = SIGNED_INTS + ("bool",)
        dts = tuple(rng.choice(pool) for _ in range(4))
        if all(x == "bool" for x in dts):
            dts = ("bool", "int32", "int64", "bool")
    elif mode == "one_float":
        dts_list = [rng.choice(SIGNED_INTS + ("bool",)) for _ in range(4)]
        dts_list[rng.randrange(4)] = rng.choice(FLOAT_DTYPES)
        dts = tuple(dts_list)
    else:
        dts = tuple(rng.choice(FLOAT_DTYPES) for _ in range(4))

    def draw(dt_name):
        return rng.choice([0, 1]) if dt_name == "bool" else rng.randint(-4, 4)

    A = [[draw(dts[0]) for _ in range(n)] for _ in range(n)]
    B = [[draw(dts[1]) for _ in range(nin)] for _ in range(n)]
    C = [[draw(dts[2]) for _ in range(n)] for _ in range(nout)]
    if nin == 1 and nout == 1 and dts[3] in SIGNED_INTS and rng.random() < 0.2:
        D = rng.randint(-2, 2)
    else:
        D = [[draw(dts[3]) for _ in range(nin)] for _ in range(nout)]

    return {
        "A": A, "B": B, "C": C, "D": D, "input": col,
        "dtype": dts[0],
        "dtype_A": dts[0], "dtype_B": dts[1], "dtype_C": dts[2], "dtype_D": dts[3],
    }


def applies(p):
    if len(p["A"]) < 2 or not p["B"] or not p["C"]:
        return False
    dt_default = p.get("dtype", "int64")
    dts = (
        p.get("dtype_A", dt_default),
        p.get("dtype_B", dt_default),
        p.get("dtype_C", dt_default),
        "int64" if isinstance(p["D"], int) else p.get("dtype_D", dt_default),
    )
    allowed = SIGNED_INTS + ("bool",)
    return all(d in allowed for d in dts) and any(d in SIGNED_INTS for d in dts)


def workaround(p):
    import numpy as np
    from scipy.signal import ss2tf

    A = np.asarray(p["A"], dtype=float)
    B = np.asarray(p["B"], dtype=float)
    C = np.asarray(p["C"], dtype=float)
    D = float(p["D"]) if isinstance(p["D"], int) else np.asarray(p["D"], dtype=float)
    num, _ = ss2tf(A, B, C, D, input=p.get("input", 0))
    num = np.atleast_2d(num)
    return [[float(v) for v in row] for row in num.tolist()]
