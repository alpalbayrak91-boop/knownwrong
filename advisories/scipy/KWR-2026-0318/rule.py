import random

FUNCS = ["dct", "dst", "idct", "idst", "dctn", "dstn", "idctn", "idstn"]


def sample(rng: random.Random):
    func = rng.choice(FUNCS)
    t = rng.choice([1, 2, 3, 4])
    if func.endswith("n"):
        shape = (rng.randint(2, 5), rng.randint(2, 6))
    elif rng.random() < 0.25:
        shape = (rng.randint(2, 4), rng.randint(2, 6))
    else:
        shape = (rng.randint(2, 9),)

    def make():
        if len(shape) == 1:
            return [round(rng.uniform(-3, 3), 3) for _ in range(shape[0])]
        return [[round(rng.uniform(-3, 3), 3) for _ in range(shape[1])] for _ in range(shape[0])]

    is_complex = rng.random() < 0.7
    p = {"func": func, "type": t, "x": make(), "complex": is_complex,
         "norm": rng.choice([None, "backward", "ortho", "ortho", "forward"]),
         "orthogonalize": rng.choice([None, False, True])}
    if is_complex and rng.random() < 0.7:
        p["x_imag"] = make()                      # otherwise the imaginary part is zero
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
    # complex input; a transform that has endpoint weights (dct/idct types 1-3, dst/idst types 2-3; DCT-I needs more than
    # 2 points along some transformed axis, for 2 points the weights cancel), and an explicit orthogonalize that differs
    # from the default, which is True exactly when norm == 'ortho'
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
    # transform the real and the imaginary part separately, as real arrays, and recombine
    y = fn(x.real, **kw) + 1j * fn(x.imag, **kw)
    return y.tolist()
