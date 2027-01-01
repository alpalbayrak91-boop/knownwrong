import ast
import fractions
import math


def _parse_num(v):
    return fractions.Fraction(v) if isinstance(v, str) else v


def _eval_node(node, vals):
    if isinstance(node, ast.Constant):
        v = node.value
        return v, (not isinstance(v, float)) and v == 0
    if isinstance(node, ast.Name):
        v = vals[node.id]
        return v, (not isinstance(v, float)) and v == 0
    if isinstance(node, ast.UnaryOp):
        v, is_ez = _eval_node(node.operand, vals)
        if isinstance(node.op, ast.USub):
            return -v, is_ez
        return v, is_ez
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fname = node.func.id
        av, a_ez = _eval_node(node.args[0], vals)
        if fname in ('sin', 'tan'):
            if a_ez:
                return 0, True
            return (math.sin(float(av)) if fname == 'sin' else math.tan(float(av))), False
        if fname == 'cos':
            return math.cos(float(av)), False
    if isinstance(node, ast.BinOp):
        lv, l_ez = _eval_node(node.left, vals)
        rv, r_ez = _eval_node(node.right, vals)
        if isinstance(node.op, ast.Mult):
            if l_ez or r_ez:
                return 0, True
            return lv * rv, False
        if isinstance(node.op, ast.Pow):
            if l_ez and float(rv) > 0:
                return 0, True
            return lv ** rv, False
        if isinstance(node.op, (ast.Add, ast.Sub)):
            res = lv + rv if isinstance(node.op, ast.Add) else lv - rv
            if lv == 0 and rv == 0:
                return 0, True
            if not isinstance(lv, float) and not isinstance(rv, float) and res == 0:
                return 0, True
            return res, False
    return 1, False


def number(v):
    import sympy
    return sympy.Rational(v) if isinstance(v, str) else v


def build(p):
    import sympy
    x, y = (sympy.Symbol(s, real=p['real'] or None) for s in 'xy')
    known = {'x': x, 'y': y, 'sin': sympy.sin, 'cos': sympy.cos, 'tan': sympy.tan}
    e = number(p['add']) + number(p['factor']) * eval(p['num'], known) * eval(p['base'], known) ** (-number(p['power']))
    e = {'': sympy.sympify, 'exp': sympy.exp, 'Abs': sympy.Abs, '1/(1 + ...)': lambda e: 1 / (1 + e)}[p['outer']](e)
    return (e, dict([(x, number(p['x']))] + ([] if p['y'] is None else [(y, number(p['y']))])))


def plain(value):
    import sympy
    return 'no finite value' if (value.has(sympy.zoo, sympy.nan, sympy.oo, -sympy.oo) or value.free_symbols) else complex(value)


def applies(p):
    if 'y' in (p['num'] + p['base']) and p['y'] is None:
        return False
    if float(_parse_num(p['power'])) <= 0:
        return False
    vals = {'x': _parse_num(p['x'])}
    if p['y'] is not None:
        vals['y'] = _parse_num(p['y'])
    tree = ast.parse(p['base'], mode='eval').body
    _, is_exact_zero = _eval_node(tree, vals)
    return is_exact_zero


def workaround(p):
    import sympy
    e, values = build(p)
    e_sub = e.subs(values, simultaneous=True)
    where, _, method = p['call'].rpartition('.')
    if where == 'Matrix':
        return plain(getattr(sympy.Matrix([e_sub, 1]), method)(p['digits'], chop=p['chop'])[0])
    if where == 'Expr':
        return plain(getattr(e_sub, method)(p['digits'], chop=p['chop']))
    return plain(sympy.N(e_sub, p['digits'], chop=p['chop']))
