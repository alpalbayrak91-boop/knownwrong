import random


def _rand_tuple(rng, allow_nan, mode, length):
    elems = []
    for i in range(length):
        if allow_nan and i == rng.randrange(length):
            elems.append(mode)
        else:
            elems.append(rng.choice(["a", "b", 1.0, 2.0]))
    if length >= 2 and allow_nan and rng.random() < 0.25:
        pos = rng.randrange(length)
        elems[pos] = mode
    return tuple(elems)


def sample(rng: random.Random):
    api = rng.choice(["series", "index", "multiindex", "dataframe"])
    shape = rng.choice(["tuple", "tuple", "nested", "complex", "plain"])
    if api == "multiindex":
        shape = "tuple"
    mode = rng.choice(["nan", "same", "clean"])

    if shape == "plain":
        v = [mode if mode != "clean" else 1.0, 2.0]
        c = [mode if mode != "clean" else rng.choice([1.0, 3.0])]
    elif shape == "complex":
        part = rng.choice(["real", "imag", "both"])
        if mode == "clean":
            t = ("cplx", 1.0, 2.0)
            ct = ("cplx", rng.choice([1.0, 3.0]), 2.0)
        else:
            m = mode
            re = m if part in ("real", "both") else 1.0
            im = m if part in ("imag", "both") else 2.0
            t = ("cplx", re, im)
            if rng.random() < 0.7:
                ct = t
            else:
                ct = ("cplx", re if part != "imag" else 9.0, im if part != "real" else 9.0)
        v = [t, ("cplx", 5.0, 6.0)]
        c = [ct]
    elif shape == "nested":
        inner = mode if mode != "clean" else 1.0
        t = ("a", (inner,))
        ct = t if rng.random() < 0.7 else ("b", (inner,))
        v = [t, ("x", (2.0,))]
        c = [ct]
    else:
        if api == "multiindex":
            a = rng.choice(["a", "b"])
            b = mode if mode != "clean" else rng.choice([1.0, 2.0])
            t = (a, b)
            ct = t if rng.random() < 0.7 else ("c" if rng.random() < 0.5 else a, b)
            other_b = rng.choice([9.0, "other_str"])
            v = [t, ("z", other_b)]
            c = [ct]
        else:
            length = rng.choice([1, 2, 3])
            if mode == "clean":
                t = tuple(rng.choice(["a", "b", 1, 2]) for _ in range(length))
                ct = t if rng.random() < 0.6 else tuple(rng.choice(["c", 9]) for _ in range(length))
            else:
                elems = [rng.choice(["a", "b", 1, 2]) for _ in range(length)]
                elems[rng.randrange(length)] = mode
                t = tuple(elems)
                if rng.random() < 0.7:
                    ct = t
                else:
                    other = list(t)
                    other.append("extra")
                    ct = tuple(other)
            v = [t, ("z", 9)]
            c = [ct]
    return {"api": api, "values": v, "comps": c}


def _has_tag(x, tag):
    if x == tag:
        return True
    if isinstance(x, tuple):
        return any(_has_tag(v, tag) for v in x)
    return False


def _is_numeric_or_na(x):
    return isinstance(x, (int, float)) or x in ("nan", "same")


def _mi_has_float_nan_level(values, matched_tuple):
    # MultiIndex materializes float64 levels as fresh PyFloatObjects on .values,
    # so even a shared NaN object fails to match.
    for pos, elem in enumerate(matched_tuple):
        if elem in ("nan", "same"):
            if all(_is_numeric_or_na(row[pos]) for row in values):
                return True
    return False


def _is_affected_pair(v, c, api, values):
    if v != c:
        return False
    if not isinstance(v, tuple):
        return False
    is_cplx = len(v) == 3 and v[0] == "cplx"
    has_nan = _has_tag(v, "nan")
    has_same = _has_tag(v, "same")
    if is_cplx:
        return has_nan or has_same
    if api == "multiindex":
        if has_nan or has_same:
            return _mi_has_float_nan_level(values, v)
        return False
    if has_nan:
        return True
    return False


def applies(p):
    api = p.get("api", "series")
    values = p["values"]
    comps = p["comps"]
    for v in values:
        for c in comps:
            if _is_affected_pair(v, c, api, values):
                return True
    return False


def _materialize(x, shared):
    if x == "nan":
        return float("nan")
    if x == "same":
        return shared
    if isinstance(x, tuple):
        if len(x) == 3 and x[0] == "cplx":
            return complex(_materialize(x[1], shared), _materialize(x[2], shared))
        return tuple(_materialize(v, shared) for v in x)
    return x


def _sentinelize(x):
    if isinstance(x, float) and x != x:
        return ("__NAN__",)
    if isinstance(x, complex):
        re = ("__NAN__",) if x.real != x.real else x.real
        im = ("__NAN__",) if x.imag != x.imag else x.imag
        return ("__CPLX__", re, im)
    if isinstance(x, tuple):
        return tuple(_sentinelize(v) for v in x)
    return x


def workaround(p):
    import pandas as pd

    shared = float("nan")
    values = [_sentinelize(_materialize(v, shared)) for v in p["values"]]
    comps = [_sentinelize(_materialize(v, shared)) for v in p["comps"]]
    return [bool(x) for x in pd.Series(values, dtype=object).isin(comps).tolist()]
