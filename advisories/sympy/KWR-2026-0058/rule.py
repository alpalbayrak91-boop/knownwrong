import random


def _norm_old(sl, n):
    start, stop, step = sl
    s0 = start or 0
    s1 = n if stop is None else stop
    st = step or 1
    if s0 < 0:
        s0 += n
    if s1 < 0:
        s1 += n
    return s0, s1, st


def _valid_on_affected(sl, n):
    s0, s1, st = _norm_old(sl, n)
    return s0 >= 0 and s1 <= n and (s1 - s0) * st >= 1


def _axis_bad(sl, n):
    start, stop, step = sl
    s0, s1, st = _norm_old(sl, n)
    if st < 0 and (s0 >= n or stop is None or s1 < -1):
        return True
    if abs(st) > 1 and (s1 - s0) % st != 0:
        return True
    return False


def _draw_slice(rng, n):
    while True:
        step = rng.choice([-2, -1, -1, 1, 1, 1, 2, 3])
        if step > 0:
            start = rng.choice([None, 0, 1, 2, -n, -n + 1, -2])
            stop = rng.choice([None, 1, 2, 3, n, -1])
        elif step == -1:
            start = rng.choice([2, 3, n - 1, n, n + 1, n + 2, -1])
            stop = rng.choice([None, 0, 1, -1, -n, -n - 1, -n - 2])
        else:
            start = rng.choice([2, 3, n - 1, n, n + 1, -1])
            stop = rng.choice([0, 1, -n, -n - 1, -n - 2])
        sl = [start, stop, step]
        if _valid_on_affected(sl, n):
            return sl


def sample(rng: random.Random):
    n = rng.randint(3, 6)
    rows = _draw_slice(rng, n)
    cols = _draw_slice(rng, n)
    return {"n": n, "rows": rows, "cols": cols}


def applies(p):
    n = p["n"]
    r, c = p["rows"], p["cols"]
    if not (_valid_on_affected(r, n) and _valid_on_affected(c, n)):
        return False
    return _axis_bad(r, n) or _axis_bad(c, n)


def workaround(p):
    from sympy import MatrixSymbol

    A = MatrixSymbol("A", p["n"], p["n"]).as_explicit()
    r, c = p["rows"], p["cols"]
    S = A[slice(r[0], r[1], r[2]), slice(c[0], c[1], c[2])]
    return [int(S.shape[0]), int(S.shape[1])]
