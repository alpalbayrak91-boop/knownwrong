import random

FUNCS = ["dct", "dst", "idct", "idst", "dctn", "dstn", "idctn", "idstn"]


def sample(rng: random.Random):
    func = rng.choice(FUNCS)
    t = rng.choice([1, 2, 3, 4])
    min_n = 2 if (t == 1 and "dct" in func) else 1
    if func.endswith("n"):
        shape = (rng.randint(min_n, 5), rng.randint(min_n, 6))
    elif rng.random() < 0.25:
        shape = (rng.randint(min_n, 4), rng.randint(min_n, 6))
    else:
        shape = (rng.randint(min_n, 9),)

    special = rng.choice(["normal", "normal", "normal", "zeros", "zero_sum", "zero_first", "zero_last"])

    def make_vec(m):
        if special == "zeros":
            return [0.0] * m
        v = [round(rng.uniform(-3, 3), 3) for _ in range(m)]
        if special == "zero_sum" and m >= 2:
            v[-1] = round(-sum(v[:-1]), 3)
        elif special == "zero_first":
            v[0] = 0.0
        elif special == "zero_last":
            v[-1] = 0.0
        return v

    def make():
        if len(shape) == 1:
            return make_vec(shape[0])
        return [make_vec(shape[1]) for _ in range(shape[0])]

    is_complex = rng.random() < 0.7
    p = {"func": func, "type": t, "x": make(), "complex": is_complex,
         "norm": rng.choice([None, "backward", "ortho", "ortho", "forward"]),
         "orthogonalize": rng.choice([None, False, True])}
    if is_complex and rng.random() < 0.7:
        p["x_imag"] = make()
    if len(shape) == 2 and not func.endswith("n"):
        p["axis"] = rng.choice([0, 1, -1])
    return p


def _lengths(p):
    """Lengths of the axes that are transformed."""
    x = p["x"]
    if not isinstance(x[0], list):
        return [len(x)]
    if p["func"].endswith("n"):
        return [len(x), len(x[0])]
    return [len(x[0])] if p.get("axis", -1) in (1, -1) else [len(x)]


def applies(p):
    if p["func"].lstrip("i").startswith("dct") and p["type"] == 1 and max(_lengths(p)) <= 2:
        return False
    weighted = (p["func"].lstrip("i").startswith("dct") and p["type"] in (1, 2, 3)) or \
        (p["func"].lstrip("i").startswith("dst") and p["type"] in (2, 3))
    return bool(p["complex"] and weighted and p["orthogonalize"] is not None
                and p["orthogonalize"] != (p["norm"] == "ortho"))


def workaround(p):
    import numpy as np
    from scipy import fft

    x = np.array(p["x"], dtype=float)
    if p["complex"]:
        imag = p.get("x_imag")
        x = x + 1j * (np.zeros_like(x) if imag is None else np.array(imag, dtype=float))
    fn = getattr(fft, p["func"])
    kw = {"type": p["type"], "norm": p["norm"], "orthogonalize": p["orthogonalize"]}
    if not p["func"].endswith("n") and x.ndim == 2:
        kw["axis"] = p.get("axis", -1)
    y = fn(x.real, **kw) + 1j * fn(x.imag, **kw)
    return y.tolist()
