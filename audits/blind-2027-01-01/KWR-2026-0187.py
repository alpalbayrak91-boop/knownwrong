import math


def applies(p):
    a = float(p['a'])
    b = float(p['b'])
    x = float(p['x'])
    if b != 1.0:
        return False
    if a.is_integer():
        return False
    if not (-0.25 < a < 0.3 and 0.0 < x < 1.0):
        return False
    ratio = (a * a) / x
    if not (1e-15 <= ratio <= 2.0):
        return False
    r_prev = 1.0
    for k in range(1, 26):
        r_k = r_prev * ((a + k - 1) ** 2) / (k * x)
        if (k > 5 and r_k >= r_prev) or r_k < 1e-15:
            return r_k >= 1.0 and int(abs(math.log10(r_k))) >= 9
        r_prev = r_k
    return r_prev >= 1.0 and int(abs(math.log10(r_prev))) >= 9


def workaround(p):
    from scipy.special import hyperu

    a = float(p['a'])
    b = float(p['b'])
    x = float(p['x'])
    if b == 1.0 and -0.25 < a < 0.3 and 0.0 < x < 1.0:
        return float(
            (x + 1.0 + 2.0 * a) * hyperu(a + 1.0, 1.0, x)
            - ((a + 1.0) ** 2) * hyperu(a + 2.0, 1.0, x)
        )
    return float(hyperu(a, b, x))
