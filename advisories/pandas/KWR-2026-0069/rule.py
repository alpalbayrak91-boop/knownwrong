import random
import re


def _split_top_level_alt(pat: str) -> list[str]:
    branches = []
    buf = []
    depth = 0
    in_class = False
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch == "\\" and i + 1 < len(pat):
            buf.append(pat[i : i + 2])
            i += 2
            continue
        if in_class:
            if ch == "]":
                in_class = False
            buf.append(ch)
        elif ch == "[":
            in_class = True
            buf.append(ch)
        elif ch == "(":
            depth += 1
            buf.append(ch)
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
        elif ch == "|" and depth == 0:
            branches.append("".join(buf))
            buf = []
        else:
            buf.append(ch)
        i += 1
    branches.append("".join(buf))
    return branches


def sample(rng: random.Random):
    api = rng.choice(["series", "index"])
    dtype = rng.choice(["string[pyarrow]", "arrow_string", "string[python]", "object"])
    case = rng.choice([True, True, False])
    a = rng.choice(["foo", "cat", "ab", "red"])
    b = rng.choice(["bar", "dog", "cd", "blue"])
    pat_kind = rng.choice([
        "bug_alt", "bug_alt_group1", "bug_alt_dollar",
        "no_caret", "grouped", "both_caret", "single", "escaped_pipe",
    ])
    if pat_kind == "bug_alt":
        pat = f"^{a}|{b}"
    elif pat_kind == "bug_alt_group1":
        pat = f"^({a})|{b}"
    elif pat_kind == "bug_alt_dollar":
        pat = f"^{a}|{b}$"
    elif pat_kind == "no_caret":
        pat = f"{a}|{b}"
    elif pat_kind == "grouped":
        pat = f"^(?:{a}|{b})"
    elif pat_kind == "both_caret":
        pat = f"^{a}|^{b}"
    elif pat_kind == "single":
        pat = f"^{a}"
    else:
        pat = f"^{a}\\|{b}"

    pool = [
        f"x{b}", f"z{b}y", b, a, f"x{a}", "zzz", f"{a}|{b}", f"x{a}|{b}",
    ]
    if not case:
        pool = [s.upper() if rng.random() < 0.5 else s for s in pool]
    n = rng.randint(2, 5)
    values = [rng.choice(pool) for _ in range(n)]
    return {"api": api, "dtype": dtype, "values": values, "pat": pat, "case": case}


def applies(p):
    if p["dtype"] not in ("string[pyarrow]", "arrow_string", "str"):
        return False
    pat = p["pat"]
    if not pat.startswith("^"):
        return False
    branches = _split_top_level_alt(pat)
    if len(branches) < 2:
        return False
    later = [b for b in branches[1:] if not b.startswith(("^", r"\A"))]
    if not later:
        return False
    flags = 0 if p.get("case", True) else re.IGNORECASE
    for v in p["values"]:
        if re.match(pat, v, flags=flags) is None:
            if any(re.search(b, v, flags=flags) is not None for b in later):
                return True
    return False


def workaround(p):
    import pandas as pd
    import pyarrow as pa

    dtype = pd.ArrowDtype(pa.string()) if p["dtype"] == "arrow_string" else p["dtype"]
    obj = pd.Index(p["values"], dtype=dtype) if p.get("api", "series") == "index" else pd.Series(p["values"], dtype=dtype)
    pat = p["pat"]
    if pat.startswith("^"):
        pat = f"^(?:{pat[1:]})"
    return [bool(v) for v in obj.str.match(pat, case=p.get("case", True)).tolist()]
