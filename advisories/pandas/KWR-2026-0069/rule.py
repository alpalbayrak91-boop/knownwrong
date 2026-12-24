import random
import re


def _split_top_level_alt(pat: str) -> list[str]:
    branches = []
    buf = []
    depth = 0
    in_class = False
    class_first = -1
    i = 0
    while i < len(pat):
        ch = pat[i]
        if ch == "\\" and i + 1 < len(pat):
            buf.append(pat[i : i + 2])
            i += 2
            continue
        if in_class:
            if ch == "]" and i > class_first:
                in_class = False
            buf.append(ch)
        elif ch == "[":
            in_class = True
            class_first = i + 2 if (i + 1 < len(pat) and pat[i + 1] == "^") else i + 1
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
    dtype = rng.choice(["string[pyarrow]", "arrow_string", "str", "string[python]", "object"])
    case = rng.choice([True, True, False])
    a = rng.choice(["foo", "cat", "ab", "red"])
    b = rng.choice(["bar", "dog", "cd", "blue"])
    end_anchor = chr(36)
    pat_kind = rng.choice([
        "bug_alt",
        "bug_alt_group1",
        "bug_alt_end",
        "bug_partial_3branch",
        "bug_double_caret",
        "no_caret",
        "grouped",
        "both_caret",
        "char_class_leading_bracket",
        "escaped_pipe",
    ])
    if pat_kind == "bug_alt":
        pat = f"^{a}|{b}"
    elif pat_kind == "bug_alt_group1":
        pat = f"^({a})|{b}"
    elif pat_kind == "bug_alt_end":
        pat = f"^{a}|{b}{end_anchor}"
    elif pat_kind == "bug_partial_3branch":
        pat = f"^{a}|^{b}|baz"
    elif pat_kind == "bug_double_caret":
        pat = f"^^{a}|{b}"
    elif pat_kind == "no_caret":
        pat = f"{a}|{b}"
    elif pat_kind == "grouped":
        pat = f"^(?:{a}|{b})"
    elif pat_kind == "both_caret":
        pat = f"^{a}|^{b}"
    elif pat_kind == "char_class_leading_bracket":
        pat = rng.choice([r"^[]|a]b", r"^[^]|a]b", r"^[a|b]c"])
    else:
        pat = f"^{a}\\|{b}"

    pool = [
        f"x{b}", f"z{b}y", b, a, f"x{a}", "xbaz", "baz",
        "xa]b", "]b", "ab", "xac", "zzz", f"{a}|{b}", f"x{a}|{b}",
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
