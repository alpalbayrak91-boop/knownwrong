"""PyArrow-backed pandas StringDtype regexes use ASCII-only character classes."""
import re


def cases():
    return [
        ("Series replace keeps accented letters", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café crème!", "Müller-Lüdenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("Index contains accepts an accented word", True,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["naïve"],
          "method": "contains", "pat": r"^\w+$"}),
        ("Series fullmatch accepts an accented word", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["naïve"],
          "method": "fullmatch", "pat": r"\w+"}),
        ("Index match accepts an initial accented letter", True,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["éclair"],
          "method": "match", "pat": r"\w+"}),
        ("Series count counts accented word characters", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café"],
          "method": "count", "pat": r"\w"}),
        ("Series contains matches Unicode digit with \\d", True,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["٢٣"],
          "method": "contains", "pat": r"\d"}),
        ("replace with ASCII-only data", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["cafe creme!", "Muller-Ludenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("count with ASCII-only data", False,
         {"api": "index", "dtype": "string[pyarrow]", "values": ["cafe"],
          "method": "count", "pat": r"\w"}),
        ("literal accented pattern has no character class", False,
         {"api": "series", "dtype": "string[pyarrow]", "values": ["café crème!", "Müller"],
          "method": "replace", "pat": "é", "repl": "e"}),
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
    if p["method"] == "replace":
        result = func(p["pat"], p["repl"], flags=flags, regex=True)
    elif p["method"] == "contains":
        result = func(p["pat"], flags=flags, regex=True)
    elif p["method"] == "count":
        result = func(p["pat"], flags=flags)
    else:
        result = func(p["pat"], flags=flags)

    values = result.tolist()
    if p["method"] == "replace":
        return [str(value) for value in values]
    if p["method"] == "count":
        return [int(value) for value in values]
    return [bool(value) for value in values]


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


def expected(p):
    return _eval_re(p, 0)
