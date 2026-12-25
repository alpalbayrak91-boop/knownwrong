import math
import random


def _reg_betainc(a, b, y):
    if y <= 0.0:
        return 0.0
    if y >= 1.0:
        return 1.0
    if y > (a + 1.0) / (a + b + 2.0):
        return 1.0 - _reg_betainc(b, a, 1.0 - y)
    ln_bt = math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(y) + b * math.log1p(-y)
    if ln_bt < -745.0:
        return 0.0
    bt = math.exp(ln_bt)
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c = 1.0
    d = 1.0 - qab * y / qap
    if abs(d) < 1e-300:
        d = 1e-300
    d = 1.0 / d
    h = d
    for m in range(1, 300):
        m2 = 2 * m
        aa = m * (b - m) * y / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * y / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        c = 1.0 + aa / c
        if abs(d) < 1e-300:
            d = 1e-300
        if abs(c) < 1e-300:
            c = 1e-300
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-14:
            break
    return bt * h / a


def sample(rng: random.Random):
    mode = rng.randrange(6)
    if mode == 0:
        df = 10.0 ** rng.uniform(-0.3, 4.0)
        nc = rng.uniform(1.5, 5.0) * rng.choice([-1.0, 1.0])
        x = rng.uniform(0.005, 0.2) * rng.choice([-1.0, 1.0])
        return {"df": df, "nc": nc, "x": x}
    if mode == 1:
        df = 10.0 ** rng.uniform(0.3, 3.5)
        nc = rng.uniform(0.5, 4.5) * rng.choice([-1.0, 1.0])
        x = (10.0 ** rng.uniform(-8.0, -4.5)) * rng.choice([-1.0, 1.0])
        return {"df": df, "nc": nc, "x": x}
    if mode == 2:
        df = 10.0 ** rng.uniform(1.0, 3.8)
        nc = rng.uniform(0.2, 1.38) * rng.choice([-1.0, 1.0])
        x = (10.0 ** rng.uniform(-3.0, -0.4)) * rng.choice([-1.0, 1.0])
        return {"df": df, "nc": nc, "x": x}
    if mode == 3:
        df = rng.uniform(0.35, 2.0)
        nc = rng.uniform(1.0, 4.5) * rng.choice([-1.0, 1.0])
        x = rng.uniform(0.01, 2.0) * rng.choice([-1.0, 1.0])
        return {"df": df, "nc": nc, "x": x}
    if mode == 4:
        df = 10.0 ** rng.uniform(0.0, 3.5)
        if rng.random() < 0.5:
            return {"df": df, "nc": 0.0, "x": rng.uniform(-2.0, 2.0)}
        nc = rng.choice([rng.uniform(0.1, 4.0), rng.uniform(-4.0, -0.8)])
        return {"df": df, "nc": nc, "x": 0.0}
    df = 10.0 ** rng.uniform(-0.2, 3.5)
    nc = rng.uniform(-4.0, 4.0)
    x = rng.uniform(0.8, 6.0) * rng.choice([-1.0, 1.0])
    return {"df": df, "nc": nc, "x": x}


def applies(p):
    df, nc, x = float(p["df"]), float(p["nc"]), float(p["x"])
    if abs(nc) <= 1e-10 or abs(x) <= 1e-10:
        return False
    k_ord = max(1.0, math.floor(0.5 * nc * nc))
    y = (x * x) / (df + x * x)
    b1 = _reg_betainc(k_ord + 0.5, 0.5 * df, y)
    b2 = _reg_betainc(k_ord + 1.0, 0.5 * df, y)
    return (b1 + b2) < 1e-10


def workaround(p):
    from scipy.integrate import quad
    from scipy.special import ndtr

    df, nc, x = float(p["df"]), float(p["nc"]), float(p["x"])
    if x == 0.0:
        return float(ndtr(-nc))
    power = 2.0 / df if df < 1.0 else 2.0
    log_c = math.log(power) + (0.5 * df) * math.log(0.5 * df) - math.lgamma(0.5 * df)

    def integrand(t):
        if t <= 0.0:
            return 0.0
        v = df * (t ** power)
        log_w = log_c + (0.5 * df * power - 1.0) * math.log(t) - 0.5 * v
        if log_w < -740.0:
            return 0.0
        return math.exp(log_w) * float(ndtr(x * math.sqrt(v / df) - nc))

    width = max(0.6, 14.0 / (math.sqrt(df) * power))
    val, _ = quad(integrand, max(0.0, 1.0 - width), 1.0 + width, epsabs=1e-13, epsrel=1e-11, limit=100)
    return float(min(1.0, max(0.0, val)))
