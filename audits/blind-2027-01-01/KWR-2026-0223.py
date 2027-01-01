from fractions import Fraction


def applies(p):
    if p.get('form') != 'Eq(0, f)' or p.get('left', 0) != 0:
        return False
    if Fraction(p['number']).denominator == 1:
        return False
    param = p.get('parameter', '1')
    unit_param = param in ('1', '1/1')
    func = p.get('function', '')
    factors = p.get('factors', [])
    if unit_param:
        if func == 'exp - 1' and not factors:
            return False
        if not func and p.get('expand') and any(root != 0 for root, _ in factors):
            return False
        if not func and len(factors) == 1 and factors[0][1] == 1 and factors[0][0] != 0:
            return False
    return True


def workaround(p):
    import sympy
    x = sympy.Symbol('x', real=p['real'] or None)
    f = sympy.prod([(x - root) ** power for root, power in p['factors']])
    if p['expand']:
        f = sympy.expand(f)
    if p['function']:
        f = f * {'log': sympy.log(x), 'sin': sympy.sin(x), 'exp - 1': sympy.exp(x) - 1}[p['function']]
    f = sympy.Rational(p['number']) * (f * sympy.sympify(p['parameter']))
    eq = {
        'Eq(0, f)': lambda: sympy.Eq(f, p['left']),
        'Eq(f, 0)': lambda: sympy.Eq(f, p['left']),
        '[Eq(0, f)]': lambda: [sympy.Eq(f, p['left'])],
        'f': lambda: f - p['left'],
    }[p['form']]()
    found = sympy.solve(eq, x, **p['options'])
    if isinstance(found, dict):
        found = [found]
    return sorted((str(sympy.simplify(s[x] if isinstance(s, dict) else s[0] if isinstance(s, tuple) else s)) for s in found))
