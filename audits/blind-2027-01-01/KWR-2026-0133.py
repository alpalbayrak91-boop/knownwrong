def applies(p):
    a, h, k, r = p['a'], p['h'], p['k'], p['r']
    if a == 0 or a == 1:
        return False
    e = a * (h * h + k * k - r * r)
    if e == 0:
        return False
    return e <= h * h + k * k


def workaround(p):
    from sympy import Eq, Rational, expand, symbols
    from sympy.geometry import Circle
    x, y = symbols('x y')
    a, h, k, r = (p['a'], p['h'], p['k'], p['r'])
    poly = expand(a * ((x - h) ** 2 + (y - k) ** 2 - r ** 2))
    if p.get('as_eq'):
        const = poly.subs({x: 0, y: 0})
        arg = Eq(poly - const, -const)
        expr = arg.lhs - arg.rhs
    else:
        expr = poly
    coeff = expr.coeff(x ** 2)
    if coeff.is_Float:
        coeff = Rational(coeff)
    norm = expand(expr / coeff)
    return float(getattr(Circle(norm), 'radius', 0))
