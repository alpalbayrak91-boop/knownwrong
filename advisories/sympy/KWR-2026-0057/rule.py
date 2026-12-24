import math
import random


def sample(rng: random.Random):
    api = rng.choice(["Integral", "integrate"])
    func = rng.choice(["sin", "cos"])
    k = rng.choice([1, 1, 2])
    den = 2
    a_num = rng.randint(-4, 4)
    span = rng.randint(1, 8)
    b_num = a_num + span
    return {"api": api, "func": func, "k": k, "a_num": a_num, "b_num": b_num, "den": den}


def _overlaps_pos_outside_first_period(func, k, a, b):
    # Period T = 2*pi/k. First period is [0, T).
    # In terms of u = k*x, first period is [0, 2*pi).
    # sin(u) > 0 on (2*m*pi, (2*m+1)*pi); cos(u) > 0 on (2*m*pi - pi/2, 2*m*pi + pi/2).
    ua, ub = k * a, k * b
    two_pi = 2.0 * math.pi
    m_lo = math.floor(ua / two_pi) - 1
    m_hi = math.ceil(ub / two_pi) + 1
    for m in range(m_lo, m_hi + 1):
        if func == "sin":
            lo, hi = 2.0 * m * math.pi, (2.0 * m + 1.0) * math.pi
        else:
            lo, hi = (2.0 * m - 0.5) * math.pi, (2.0 * m + 0.5) * math.pi
        # Intersect (lo, hi) with (ua, ub)
        s = max(lo, ua)
        e = min(hi, ub)
        if e - s <= 1e-12:
            continue
        # Subtract [0, 2*pi] from (s, e)
        if s < -1e-12 or e > two_pi + 1e-12:
            return True
    return False


def applies(p):
    a = p["a_num"] * math.pi / p["den"]
    b = p["b_num"] * math.pi / p["den"]
    return _overlaps_pos_outside_first_period(p["func"], p["k"], a, b)


def workaround(p):
    import sympy

    x = sympy.symbols("x")
    k = p["k"]
    f = sympy.sin(k * x) if p["func"] == "sin" else sympy.cos(k * x)
    a = sympy.Rational(p["a_num"], p["den"]) * sympy.pi
    b = sympy.Rational(p["b_num"], p["den"]) * sympy.pi
    period = sympy.Rational(2, k) * sympy.pi
    total = sympy.S.Zero
    cur = a
    while cur < b:
        m = int(sympy.floor(cur / period))
        nxt = min(b, (m + 1) * period)
        lo = cur - m * period
        hi = nxt - m * period
        total += sympy.integrate(sympy.Abs(f), (x, lo, hi))
        cur = nxt
    return float(total.evalf())
