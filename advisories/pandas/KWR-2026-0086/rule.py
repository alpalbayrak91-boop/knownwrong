"""Condition and workaround for KWR-2026-0086."""


def _is_float_prefix(prefix):
    s = prefix.strip().lower()
    if s in ("inf", "+inf", "-inf", "infinity", "+infinity", "-infinity"):
        return True
    if any(ch in s for ch in (".", "e")):
        try:
            float(s)
            return True
        except ValueError:
            return False
    return False


def _can_parse_float(s):
    try:
        float(s.strip())
        return True
    except ValueError:
        return False


def sample(rng):
    fn = rng.choice(["read_csv", "read_table", "to_numeric"])
    kind = rng.choice(["int", "bool", "float", "sci", "inf", "str"])
    has_nul = rng.choice([True, False])
    suffix = rng.choice(["", "xyz", "123"])
    quoted = rng.choice([True, False])

    if fn == "to_numeric":
        if kind in ("bool", "str"):
            kind = rng.choice(["int", "float", "sci", "inf"])
        if kind == "int":
            base = [str(rng.randint(-10, 20)) for _ in range(3)]
        elif kind == "float":
            base = [f"{rng.randint(-5, 10)}.{rng.randint(1, 9)}" for _ in range(3)]
        elif kind == "sci":
            base = [f"{rng.randint(1, 9)}e{rng.randint(1, 3)}" for _ in range(3)]
        else:
            base = ["1.0", "inf", "2.0"]
        if has_nul:
            base[1] = base[1] + "\x00" + suffix
        return {"fn": "to_numeric", "vals": base}

    engine = rng.choice(["c", "python"])
    if kind == "int":
        base = [str(rng.randint(-10, 20)) for _ in range(3)]
    elif kind == "bool":
        base = [rng.choice(["True", "False"]) for _ in range(3)]
    elif kind == "float":
        base = [f"{rng.randint(-5, 10)}.{rng.randint(1, 9)}" for _ in range(3)]
    elif kind == "sci":
        base = [f"{rng.randint(1, 9)}e{rng.randint(1, 3)}" for _ in range(3)]
    elif kind == "str":
        base = ["abc", "def", "ghi"]
    else:
        base = ["1.0", "inf", "2.0"]

    if has_nul:
        base[1] = base[1] + "\x00" + suffix
    lines = ["a"] + [f'"{v}"' if quoted else v for v in base]
    return {"fn": fn, "csv": "\n".join(lines) + "\n", "engine": engine}


def applies(p):
    fn = p.get("fn", "read_csv")
    if fn == "to_numeric":
        for v in p["vals"]:
            if "\x00" in v and _is_float_prefix(v.split("\x00", 1)[0]):
                return True
        return False

    rows = p["csv"].splitlines()[1:]
    fields = [r[1:-1] if len(r) >= 2 and r[0] == '"' and r[-1] == '"' else r for r in rows]
    nul_fields = [f for f in fields if "\x00" in f]
    if not nul_fields:
        return False
    engine = p.get("engine", "c")
    if engine == "c":
        return True
    if engine == "python":
        all_float_after_trunc = all(_can_parse_float(f.split("\x00", 1)[0]) for f in fields)
        any_float_nul = any(_is_float_prefix(f.split("\x00", 1)[0]) for f in nul_fields)
        return all_float_after_trunc and any_float_nul
    return False


def workaround(p):
    import pandas as pd
    from io import StringIO

    fn = p.get("fn", "read_csv")
    if fn == "to_numeric":
        cleaned = [None if "\x00" in v else v for v in p["vals"]]
        res = pd.to_numeric(pd.Series(cleaned), errors="coerce")
        return [str(v) for v in res.tolist()]

    df = getattr(pd, fn)(StringIO(p["csv"]), engine="python", dtype=str)
    return [str(v) for v in df["a"].tolist()]
