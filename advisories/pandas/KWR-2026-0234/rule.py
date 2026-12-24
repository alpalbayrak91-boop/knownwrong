import random
import re


_UNICODE_ESCAPES = (r"\w", r"\W", r"\d", r"\D", r"\s", r"\S", r"\b", r"\B")


def sample(rng: random.Random):
    api = rng.choice(["series", "index"])
    dtype = rng.choice(["string[pyarrow]", "string[pyarrow]", "string[python]", "object"])
    method = rng.choice(["replace", "contains", "match", "fullmatch", "count"])
    flags = 0
    pat = rng.choice([
        r"\w+", r"^\w+$", r"[^\w\s]", r"\w",
        r"\d", r"\D", r"\s", r"\S",
        r"\bcafé\b", r"caf\Bé", "é", "[a-z]+",
    ])
    pool = [
        "café", "café!", "naïve", "éclair", "Müller",
        "٢٣", "a\u00a0b", "\u00a0",
        "cafe", "naive", "hello world", "123",
    ]
    n = rng.randint(1, 3)
    values = [rng.choice(pool) for _ in range(n)]
    p = {"api": api, "dtype": dtype, "values": values, "method": method, "pat": pat, "flags": flags}
    if method == "replace":
        p["repl"] = ""
    return p


def _eval_re(p, extra_flags=0):
    pattern = re.compile(p["pat"], p.get("flags", 0) | extra_flags)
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
    if p.get("flags", 0) != 0:
        return False
    if not any(tok in p["pat"] for tok in _UNICODE_ESCAPES):
        return False
    if all(v.isascii() for v in p["values"]):
        return False
    return _eval_re(p, 0) != _eval_re(p, re.ASCII)


def workaround(p):
    import pandas as pd

    obj = pd.Index(p["values"], dtype="object") if p.get("api", "series") == "index" else pd.Series(p["values"], dtype="object")
    func = getattr(obj.str, p["method"])
    flags = p.get("flags", 0)
    if p["method"] == "replace":
        result = func(p["pat"], p["repl"], flags=flags, regex=True)
    elif p["method"] == "contains":
        result = func(p["pat"], flags=flags, regex=True)
    else:
        result = func(p["pat"], flags=flags)

    values = result.tolist()
    if p["method"] == "replace":
        return [str(value) for value in values]
    if p["method"] == "count":
        return [int(value) for value in values]
    return [bool(value) for value in values]
