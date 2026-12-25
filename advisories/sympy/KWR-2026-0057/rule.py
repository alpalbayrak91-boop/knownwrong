import math
import random


def sample(rng: random.Random):
    api = rng.choice(["Integral", "integrate"])
    func = rng.choice(["sin", "cos"])
    k = rng.choice([-3, -2, -1, 1, 1, 2, 3])
    den = rng.choice([1, 2, 3, 4])
    if rng.random() < 0.25:
        a_num = rng.randint(-den, 2 * den)
        span = rng.randint(-2 * den, 2 * den)
    else:
        a_num = rng.randint(-4 * den, 4 * den)
        span = rng.randint(-6 * den, 6 * den)
    if span == 0 and rng.random() < 0.6:
        span = rng.choice([-den, den])
    b_num = a_num + span
    return {"api": api, "func": func, "k": k, "a_num": a_num, "b_num": b_num, "den": den}


def _overlaps_pos_outside_first_period(func, k, a, b):
    ak = abs(k)
    lo_x, hi_x = (a, b) if a <= b else (b, a)
    if hi_x - lo_x <= 1e-12:
        return False
    ua, ub = ak * lo_x, ak * hi_x
    two_pi = 2.0 * math.pi
    m_lo = math.floor(ua / two_pi) - 1
    m_hi = math.ceil(ub / two_pi) + 1
    for m in range(m_lo, m_hi + 1):
        if func == "sin":
            lo, hi = 2.0 * m * math.pi, (2.0 * m + 1.0) * math.pi
        else:
            lo, hi = (2.0 * m - 0.5) * math.pi, (2.0 * m + 0.5) * math.pi
        s = max(lo, ua)
        e = min(hi, ub)
        if e - s <= 1e-12:
            continue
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
    ak = abs(p["k"])
    f = sympy.sin(ak * x) if p["func"] == "sin" else sympy.cos(ak * x)
    a = sympy.Rational(p["a_num"], p["den"]) * sympy.pi
    b = sympy.Rational(p["b_num"], p["den"]) * sympy.pi
    sign = 1
    if a > b:
        a, b = b, a
        sign = -1
    period = sympy.Rational(2, ak) * sympy.pi
    m_a = int(sympy.floor(a / period))
    m_b = int(sympy.floor(b / period))
    if m_a == m_b:
        total = sympy.integrate(sympy.Abs(f), (x, a - m_a * period, b - m_a * period))
    else:
        total = sympy.integrate(sympy.Abs(f), (x, a - m_a * period, period))
        if m_b - m_a > 1:
            total += (m_b - m_a - 1) * sympy.integrate(sympy.Abs(f), (x, 0, period))
        if b > m_b * period:
            total += sympy.integrate(sympy.Abs(f), (x, 0, b - m_b * period))
    return float((sign * total).evalf())
