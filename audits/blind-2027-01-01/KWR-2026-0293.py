import math


def applies(p):
    if not p.get('real', False):
        return False
    a, b, k = p['a'], p['b'], p['k']
    if not (a > 0 and b > 0):
        return False
    if not isinstance(k, int) or isinstance(k, bool) or k == 0:
        return False
    uses_manual = (p['fn'] == 'manualintegrate') or bool(p.get('manual', False))
    if not uses_manual:
        return False
    val = math.sin(abs(k) * p['point']) if p['trig'] == 'sin' else math.cos(abs(k) * p['point'])
    return val < 0


def workaround(p):
    import sympy as sp
    x = sp.Symbol('x', real=True) if p['real'] else sp.Symbol('x')
    a, b, k = (p['a'], p['b'], p['k'])
    integrand = (sp.cos(k * x) / (a + b * sp.sin(k * x) ** 2)) if p['trig'] == 'sin' else (sp.sin(k * x) / (a + b * sp.cos(k * x) ** 2))
    antiderivative = sp.integrate(integrand, x, manual=False)
    return float(sp.diff(antiderivative, x).subs(x, p['point']))
