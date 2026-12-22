"""PyArrow-backed pandas string regexes use ASCII-only character classes."""
import re


def cases():
    return [
        ("replace keeps accented letters", True,
         {"values": ["café crème!", "Müller-Lüdenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("contains accepts an accented word", True,
         {"values": ["naïve"], "method": "contains", "pat": r"^\w+$"}),
        ("fullmatch accepts an accented word", True,
         {"values": ["naïve"], "method": "fullmatch", "pat": r"\w+"}),
        ("count includes an accented letter", True,
         {"values": ["café"], "method": "count", "pat": r"\w"}),
        ("match accepts an initial accented letter", True,
         {"values": ["éclair"], "method": "match", "pat": r"\w+"}),
        ("replace with ASCII-only data", False,
         {"values": ["cafe creme!", "Muller-Ludenscheidt"],
          "method": "replace", "pat": r"[^\w\s]", "repl": ""}),
        ("contains with ASCII-only data", False,
         {"values": ["naive"], "method": "contains", "pat": r"^\w+$"}),
        ("fullmatch with ASCII-only data", False,
         {"values": ["naive"], "method": "fullmatch", "pat": r"\w+"}),
        ("count with ASCII-only data", False,
         {"values": ["cafe"], "method": "count", "pat": r"\w"}),
        ("match with ASCII-only data", False,
         {"values": ["eclair"], "method": "match", "pat": r"\w+"}),
        ("literal accented pattern has no character class", False,
         {"values": ["café crème!", "Müller"], "method": "replace",
          "pat": "é", "repl": "e"}),
        ("object dtype uses Unicode-aware regexes", False,
         {"values": ["café!"], "method": "replace", "pat": r"[^\w\s]",
          "repl": "", "dtype": "object"}),
    ]


def observed(p):
    import pandas as pd

    ser = pd.Series(p["values"], dtype=p.get("dtype", "string[pyarrow]"))
    func = getattr(ser.str, p["method"])
    if p["method"] == "replace":
        result = func(p["pat"], p["repl"], regex=True)
    elif p["method"] == "contains":
        result = func(p["pat"], regex=True)
    else:
        # match, fullmatch and count are always regular-expression operations.
        result = func(p["pat"])

    values = result.tolist()
    if p["method"] == "replace":
        return [str(value) for value in values]
    if p["method"] == "count":
        return [int(value) for value in values]
    return [bool(value) for value in values]


def expected(p):
    # Python's re documentation states: "\w matches Unicode word characters".
    # The corresponding pandas operations are re.search for contains, re.match
    # for match, re.fullmatch for fullmatch, re.sub for replace, and a count of
    # non-overlapping matches for count.
    pattern = re.compile(p["pat"])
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
        else:
            result.append(len(pattern.findall(text)))
    return result
