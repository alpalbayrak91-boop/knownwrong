"""PyArrow-backed pandas StringDtype regexes use ASCII-only character classes."""
import re


def cases():
    return [
        ("Series replace keeps accented letters", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café crème!", "Müller-Lüdenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("Index contains accepts an accented word", True,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["naïve"],
          "method": "contains", "pat": r"^\w+\Z"}),
        ("Series contains case=False accepts uppercase accented word", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["NAÏVE"],
          "method": "contains", "pat": r"^\w+\Z", "case": False}),
        ("Series match flags=IGNORECASE accepts accented word", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["éclair"],
          "method": "match", "pat": r"\w+", "flags": int(re.IGNORECASE)}),
        ("Series fullmatch accepts an accented word", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["naïve"],
          "method": "fullmatch", "pat": r"\w+"}),
        ("Series count counts accented word characters", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café"],
          "method": "count", "pat": r"\w"}),
        ("Series replace honors word boundary around accented letters", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café"],
          "method": "replace", "pat": r"\b[a-zé]+\b", "repl": "_"}),
        ("Series contains matches Unicode digit with \\d", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["٢٣"],
          "method": "contains", "pat": r"\d"}),
        ("replace with ASCII-only data", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["cafe creme!", "Muller-Ludenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("replace case=False falls back to Python regex", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café!"],
          "method": "replace", "pat": r"[^\w\s]", "repl": "", "case": False}),
        ("escaped backslash literal \\\\w is unaffected", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": [r"\w café"],
          "method": "replace", "pat": r"\\w", "repl": "X"}),
        ("object dtype uses Unicode-aware regexes", False,
         {"api": "series", "dtype": "object", "values": ["café!"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
    ]


def observed(p):
    import pandas as pd

    dtype = p.get("dtype", "string[pyarrow]")
    obj = pd.Index(p["values"], dtype=dtype) if p.get("api", "series") == "index" else pd.Series(p["values"], dtype=dtype)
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


def expected(p):
    return _eval_re(p, 0)
