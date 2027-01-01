import math


def applies(p):
    if not p.get('shared', False):
        return False
    if p.get('meth', 'gcd') not in ('gcd', 'poly_gcd', 'lcm', 'poly_lcm'):
        return False
    fa, fb, r, c = p['fa'], p['fb'], p['r'], p['c']
    if c == 0 or r <= 0:
        return False
    if fa * fb <= 0:
        return False
    if not (1 <= abs(fb) < abs(fa)):
        return False
    return 99 * math.isqrt(2 * r + 29) <= 2 * r


def workaround(p):
    from sympy import Poly, Symbol, gcd, gcdex, primitive
    x = Symbol('x')
    f = sum((v * x ** i for i, v in enumerate(p['a'])))
    h = sum((v * x ** i for i, v in enumerate(p['b'])))
    pf = Poly(f, x, domain='ZZ')
    ph = Poly(h, x, domain='ZZ')
    g_raw = gcdex(f, h, x)[2]
    _, prim = primitive(g_raw)
    cont = gcd(pf.content(), ph.content())
    g = Poly(cont * prim, x, domain='ZZ')
    if g.LC() < 0:
        g = -g
    meth = p.get('meth', 'gcd')
    if meth in ('lcm', 'poly_lcm'):
        prod = Poly(f * h, x, domain='ZZ')
        result = prod.quo(g)
        if result.LC() < 0:
            result = -result
    else:
        result = g
    return [int(v) for v in reversed(result.all_coeffs())]
