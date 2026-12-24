import random
import re


_UNICODE_ESCAPES = {r"\w", r"\W", r"\d", r"\D", r"\s", r"\S", r"\b", r"\B"}


def _has_unicode_escape(pat: str) -> bool:
    return any(m.group(0) in _UNICODE_ESCAPES for m in re.finditer(r"\\.", pat))


def sample(rng: random.Random):
    api = rng.choice(["series", "index"])
    dtype = rng.choice(["string[pyarrow]", "string[pyarrow]", "str", "str", "string[python]", "object"])
    method = rng.choice(["replace", "contains", "match", "fullmatch", "count"])
    flags = rng.choice([0, 0, 0, 0, int(re.IGNORECASE)])
    pat = rng.choice([
        r"\w+", r"^\w+", r"[^\w\s]", r"\W+",
        r"\d+", r"\D+", r"\s+", r"\S+",
        r"\b[a-zé]+\b", r"[a-zé]+\B", r"\\w", "é", "[a-zA-Z]+",
    ])
    pool = [
        "café", "café!", "naïve", "NAÏVE", "éclair", "Müller-Lüdenscheidt",
        "üçgen", "Москва", "٢٣", "a\u00a0b", r"\w café",
        "cafe", "naive", "hello world", "123",
    ]
    n = rng.randint(2, 3)
    values = [rng.choice(pool) for _ in range(n)]
    p = {"api": api, "dtype": dtype, "values": values, "method": method, "pat": pat, "flags": flags}
    if method != "count" and flags == 0:
        p["case"] = rng.choice([True, True, False])
    if method == "replace":
        p["repl"] = rng.choice(["", "_"])
    return p


def _eval_re(p, extra_flags=0):
    eff_flags = p.get("flags", 0) | (0 if p.get("case", True) else re.IGNORECASE) | extra_flags
    pattern = re.compile(p["pat"], eff_flags)
    result = []
    for text in p["values"]:
        if p["method"] == "replace":
            result.append(pattern.sub(p["repl"], text))
        elif p["method"] == "contains":
            result.append(pattern.search(text) is not None)
        elif p["method"] == "match":
            result.append(pattern.match(text) is not None)
        elif p["method"] == "fullmatch":
            result.append(pattern.fullmatch(text) is not None)
        elif p["method"] == "count":
            result.append(len(pattern.findall(text)))
        else:
            raise ValueError(p["method"])
    return result


def applies(p):
    if p.get("dtype", "string[pyarrow]") not in ("string[pyarrow]", "str"):
        return False
    method = p["method"]
    flags = p.get("flags", 0)
    case = p.get("case", True)
    if flags != 0:
        if not (method == "match" and flags == int(re.IGNORECASE) and case):
            return False
    if not case and method == "replace":
        return False
    if not _has_unicode_escape(p["pat"]):
        return False
    if all(v.isascii() for v in p["values"]):
        return False
    return _eval_re(p, 0) != _eval_re(p, re.ASCII)


def workaround(p):
    import pandas as pd

    obj = pd.Index(p["values"], dtype="string[python]") if p.get("api", "series") == "index" else pd.Series(p["values"], dtype="string[python]")
    func = getattr(obj.str, p["method"])
    flags = p.get("flags", 0)
    kwargs = {}
    if flags != 0:
        kwargs["flags"] = flags
    if p["method"] != "count" and flags == 0 and "case" in p:
        kwargs["case"] = p["case"]
    if p["method"] == "replace":
        result = func(p["pat"], p["repl"], regex=True, **kwargs)
    elif p["method"] == "contains":
        result = func(p["pat"], regex=True, **kwargs)
    else:
        result = func(p["pat"], **kwargs)

    values = result.tolist()
    if p["method"] == "replace":
        return [str(value) for value in values]
    if p["method"] == "count":
        return [int(value) for value in values]
    return [bool(value) for value in values]
