"""Condition and workaround for KWR-2026-0009."""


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


def sample(rng):
    old_assump = rng.choice([False, True])
    kind = rng.choice(["quot", "pow", "pow", "poly"])
    if kind == "quot":
        num = rng.choice(["0", "1", "2", "3", "x", "-x", "y", "-y", "x+1"])
        den = rng.choice(["x", "-x", "y", "-y"])
        den_pow = rng.choice([1, 2, 3])
        if rng.random() < 0.8:
            assump = ["int_x", "int_y"]
            extra = rng.choice([None, "pos_x", "neg_x", "pos_y", "neg_y", "nz_y"])
            if extra:
                assump.append(extra)
        else:
            assump = rng.choice([["real_x", "real_y"], ["rat_x", "rat_y"], ["int_x", "real_y"]])
        return {"kind": "quot", "num": num, "den": den, "den_pow": den_pow, "assump": assump, "old_assump": old_assump}

    if kind == "pow":
        base = rng.choice(["x", "0", "2", "-2", "3", "-1", "1"])
        exp = rng.choice(["y", "-y", "-x", "2", "3", "-1", "-2", "0"])
        if base == "x" and exp == "-x":
            exp = "y"
        if rng.random() < 0.85:
            assump = ["int_x", "int_y"]
            extras = rng.choice([
                [],
                ["pos_y"],
                ["nonneg_y"],
                ["nz_x", "nonneg_y"],
                ["neg_y"],
                ["pos_x"],
                ["neg_x"],
                ["nz_x"],
            ])
            assump.extend(extras)
        else:
            assump = rng.choice([["real_x", "real_y"], ["rat_x", "rat_y"]])
        return {"kind": "pow", "base": base, "exp": exp, "assump": assump, "old_assump": old_assump}

    op = rng.choice(["mul", "add"])
    assump = rng.choice([["int_x", "int_y"], ["real_x", "real_y"]])
    return {"kind": "poly", "op": op, "assump": assump, "old_assump": old_assump}


def applies(p):
    a = set(p["assump"])
    kind = p["kind"]
    if kind == "poly":
        return False
    if kind == "quot":
        num, den, den_pow = p["num"], p["den"], p["den_pow"]
        if _is_cancelled_quot(num, den, den_pow):
            return False
        return _is_known_int(num, a) and _is_known_int(den, a)
    if kind == "pow":
        base, exp = p["base"], p["exp"]
        if _is_const(base) and _is_const(exp):
            return False
        if base == "0" and exp.startswith("-"):
            return _is_known_int(exp, a)
        if base == "0" and _is_known_pos(exp, a) and not exp.startswith("-"):
            return False
        if not (_is_known_int(base, a) and _is_known_int(exp, a)):
            return False
        if base in ("1", "-1") or exp == "0":
            return False
        if _is_known_pos(exp, a):
            return False
        if _is_known_nonneg(exp, a) and _is_known_nz(base, a):
            return False
        return True
    return False


def workaround(p):
    from sympy import Integer, Pow, Q, S, Symbol, ask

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
    else:
        expr = x * y if p["op"] == "mul" else x + y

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

    ans = ask(Q.integer(expr), assump)
    if ans is not None:
        for pw in expr.atoms(Pow):
            base, exp = pw.as_base_exp()
            if ans is True:
                safe = (
                    base in (1, -1)
                    or ask(Q.positive(exp), assump) is True
                    or (ask(Q.nonnegative(exp), assump) is True and ask(Q.nonzero(base), assump) is True)
                )
                if not safe:
                    return None
            elif ans is False and (base == 0 or base is S.ComplexInfinity or (isinstance(base, Pow) and base.base == 0)):
                return None
    return None if ans is None else bool(ans)
