def applies(p):
    if p['scale'] == 0 or p['a'] == 0 or p['power'] != 1:
        return False
    if p['at'] != p['a']:
        return False
    if p['mode'] not in ('derivative', 'quotient'):
        return False
    fn = p['fn']
    d = p['dir']
    if fn == 'gruntz':
        return d in (None, '+', '-')
    if fn in ('limit', 'expr_limit'):
        return d in (None, '+', '-', '+-')
    return False


def workaround(p):
    import sympy as sp
    x, a, c = sp.Symbol('x'), p['a'], p['scale']
    fn = p['fn']
    direction = p['dir']
    b = 1 - a / x
    g = x / a

    def _lim(expr):
        if fn == 'gruntz':
            return sp.gruntz(expr, x, p['at'], dir='+' if direction is None else direction)
        if fn == 'expr_limit':
            return expr.limit(x, p['at']) if direction is None else expr.limit(x, p['at'], dir=direction)
        return sp.limit(expr, x, p['at']) if direction is None else sp.limit(expr, x, p['at'], dir=direction)

    if p['mode'] == 'quotient':
        res = c * _lim(b ** (g - 1)) * _lim(sp.cancel(b / (x - a)))
    elif p['mode'] == 'derivative':
        res = c * _lim(b ** (g - 1)) * _lim(sp.diff(g, x) * b * sp.log(b) + g * sp.diff(b, x))
    else:
        res = _lim(c * b ** (p['power'] * g))
    return float(res)
