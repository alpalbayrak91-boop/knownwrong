"""sympy.ask(Q.integer(...)) wrongly reports integer powers/quotients as integers."""


def cases():
    return [
        ("x/y with integer x, y", True, {"kind": "quot", "num": "x", "den": "y", "den_pow": 1, "assump": ["int_x", "int_y"]}),
        ("1/x with integer x", True, {"kind": "quot", "num": "1", "den": "x", "den_pow": 1, "assump": ["int_x"]}),
        ("2/x with integer x", True, {"kind": "quot", "num": "2", "den": "x", "den_pow": 1, "assump": ["int_x"]}),
        ("x**y with integer x, y", True, {"kind": "pow", "base": "x", "exp": "y", "assump": ["int_x", "int_y"]}),
        ("2**y with integer y", True, {"kind": "pow", "base": "2", "exp": "y", "assump": ["int_y"]}),
        ("x**y with integer x, nonnegative y", True, {"kind": "pow", "base": "x", "exp": "y", "assump": ["int_x", "int_y", "nonneg_y"]}),
        ("x**y with integer x, positive y", False, {"kind": "pow", "base": "x", "exp": "y", "assump": ["int_x", "int_y", "pos_y"]}),
        ("x**y with nonzero integer x, nonnegative y", False, {"kind": "pow", "base": "x", "exp": "y", "assump": ["int_x", "int_y", "nz_x", "nonneg_y"]}),
        ("(-1)**y with integer y", False, {"kind": "pow", "base": "-1", "exp": "y", "assump": ["int_y"]}),
        ("x**2 with integer x", False, {"kind": "pow", "base": "x", "exp": "2", "assump": ["int_x"]}),
        ("x*y with integer x, y", False, {"kind": "poly", "op": "mul", "assump": ["int_x", "int_y"]}),
        ("x/y with real x, y", False, {"kind": "quot", "num": "x", "den": "y", "den_pow": 1, "assump": ["real_x", "real_y"]}),
    ]


def _build(p):
    from sympy import Integer, Q, Symbol

    x = Symbol("x", integer=True) if p.get("old_assump") and "int_x" in p["assump"] else Symbol("x")
    y = Symbol("y", integer=True) if p.get("old_assump") and "int_y" in p["assump"] else Symbol("y")

    def atom(tok):
        if tok == "x":
            return x
        if tok == "y":
            return y
        if tok == "-x":
            return -x
        if tok == "-y":
            return -y
        if tok == "x+1":
            return x + 1
        return Integer(int(tok))

    kind = p["kind"]
    if kind == "quot":
        expr = atom(p["num"]) / (atom(p["den"]) ** p["den_pow"])
    elif kind == "pow":
        expr = atom(p["base"]) ** atom(p["exp"])
    elif kind == "poly":
        expr = x * y if p["op"] == "mul" else x + y
    else:
        raise ValueError(kind)

    pmap = {
        "int_x": Q.integer(x),
        "int_y": Q.integer(y),
        "pos_x": Q.positive(x),
        "neg_x": Q.negative(x),
        "nz_x": Q.nonzero(x),
        "nonneg_x": Q.nonnegative(x),
        "pos_y": Q.positive(y),
        "neg_y": Q.negative(y),
        "nz_y": Q.nonzero(y),
        "nonneg_y": Q.nonnegative(y),
        "real_x": Q.real(x),
        "real_y": Q.real(y),
        "rat_x": Q.rational(x),
        "rat_y": Q.rational(y),
    }
    assump = True
    for key in p["assump"]:
        assump = pmap[key] if assump is True else (assump & pmap[key])
    return expr, assump


def _is_const(tok):
    return tok not in ("x", "y", "-x", "-y", "x+1")


def _is_known_int(tok, a):
    if tok in ("x", "-x", "x+1"):
        return "int_x" in a
    if tok in ("y", "-y"):
        return "int_y" in a
    return True


def _is_known_pos(tok, a):
    if tok == "x":
        return "pos_x" in a or ("nz_x" in a and "nonneg_x" in a)
    if tok == "-x":
        return "neg_x" in a
    if tok == "y":
        return "pos_y" in a or ("nz_y" in a and "nonneg_y" in a)
    if tok == "-y":
        return "neg_y" in a
    if tok == "x+1":
        return "nonneg_x" in a or "pos_x" in a
    return int(tok) > 0


def _is_known_nonneg(tok, a):
    if _is_known_pos(tok, a):
        return True
    if tok == "x":
        return "nonneg_x" in a
    if tok == "y":
        return "nonneg_y" in a
    if tok in ("-x", "-y", "x+1"):
        return False
    return int(tok) >= 0


def _is_known_nz(tok, a):
    if tok == "x":
        return any(k in a for k in ("nz_x", "pos_x", "neg_x"))
    if tok == "y":
        return any(k in a for k in ("nz_y", "pos_y", "neg_y"))
    if tok in ("-x", "-y"):
        return _is_known_nz(tok[1:], a)
    if tok == "x+1":
        return "nonneg_x" in a or "pos_x" in a
    return int(tok) != 0


def _is_cancelled_quot(num, den, den_pow):
    if num == "0":
        return True
    if den_pow == 1:
        if num == den:
            return True
        if (num == f"-{den}") or (den == f"-{num}"):
            return True
    return False


def expected(p):
    a = set(p["assump"])
    kind = p["kind"]
    if kind == "poly":
        return True if ("int_x" in a and "int_y" in a) else None
    if kind == "quot":
        if _is_cancelled_quot(p["num"], p["den"], p["den_pow"]):
            return True
        return None
    if kind == "pow":
        base, exp = p["base"], p["exp"]
        if base == "1" or exp == "0":
            return True
        if _is_const(base) and _is_const(exp):
            bi, ei = int(base), int(exp)
            if ei >= 0:
                return True
            return bi in (1, -1)
        if base == "0" and exp.startswith("-"):
            return None
        if base == "0" and _is_known_pos(exp, a) and not exp.startswith("-"):
            return True
        if not (_is_known_int(base, a) and _is_known_int(exp, a)):
            return None
        if base == "-1":
            return True
        if _is_known_pos(exp, a):
            return True
        if _is_known_nonneg(exp, a) and _is_known_nz(base, a):
            return True
        return None
    raise ValueError(kind)


def observed(p):
    from sympy import Q, ask

    expr, assump = _build(p)
    ans = ask(Q.integer(expr), assump)
    return None if ans is None else bool(ans)
