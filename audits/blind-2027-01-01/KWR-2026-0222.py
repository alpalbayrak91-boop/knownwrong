import math


def _squarefree(n):
    an = abs(n)
    if an == 0:
        return 0, 0
    s = 1
    d = 2
    while d * d <= an:
        while an % (d * d) == 0:
            an //= d * d
            s *= d
        d += 1
    return s, (-an if n < 0 else an)


def applies(p):
    a, b, c = p['a'], p['b'], p['c']
    if a == 0 or b == 0:
        return False
    disc = b * b - 4 * a * c
    if disc == 0:
        return False
    if disc > 0:
        rt = math.isqrt(disc)
        if rt * rt == disc:
            return False
    s, _ = _squarefree(disc)
    num_b = -b
    num_s = p['sign'] * s
    den = 2 * a
    if den < 0:
        num_b, num_s, den = -num_b, -num_s, -den
    g = math.gcd(math.gcd(abs(num_b), abs(num_s)), den)
    num_b //= g
    num_s //= g
    den //= g
    sa = math.isqrt(abs(a))
    if sa * sa == abs(a) and den == sa and math.gcd(abs(num_b), abs(num_s)) == 1:
        return False
    return True


def workaround(p):
    import sympy as sp
    x = sp.Symbol('x')
    a, b, c, sign = (p['a'], p['b'], p['c'], p['sign'])
    disc = b * b - 4 * a * c
    r1 = (-b + sp.sqrt(disc)) / (2 * a)
    r2 = (-b - sp.sqrt(disc)) / (2 * a)
    r = r1 if sign == 1 else r2
    factored = a * (x - r1) * (x - r2)
    val = complex(sp.residue(1 / factored, x, r).evalf())
    re, im = round(val.real, 8), round(val.imag, 8)
    return [0.0 if re == 0.0 else re, 0.0 if im == 0.0 else im]
