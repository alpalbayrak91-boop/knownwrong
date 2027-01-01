def applies(p):
    return (
        p.get('basic', True) is True
        and p.get('cls') in ('Sum', 'Integral')
        and p.get('inf') in ('pos', 'neg')
        and p.get('form') in ('log', 'tele')
        and p.get('a', 0) != 0
    )


def workaround(p):
    from sympy import Integral, Rational, Sum, Symbol, log, oo
    k, a, b = Symbol('k'), p['a'], p['b']
    body = (
        (-log(1 + Rational(a, b) / k) + Rational(a, b) / k)
        if p['form'] == 'log'
        else (Rational(a, 1) / k - Rational(a, 1) / (k + b))
        if p['form'] == 'tele'
        else (Rational(a, b) / k ** 2)
    )
    lim = (k, 1, oo) if p['inf'] == 'pos' else (k, -oo, -b - 2) if p['inf'] == 'neg' else (k, 1, 8)
    cls = Sum if p['cls'] == 'Sum' else Integral
    expr = cls(body, lim)
    res = expr.func(expr.function.expand(basic=p['basic']), *expr.limits)
    return int(res.count(cls))
