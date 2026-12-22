"""pandas Series.str.match on string[pyarrow] dtype fails to anchor the whole alternation."""
import re


def cases():
    return [
        ("^foo|bar, xbar", True, {"values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^foo|bar"}),
        ("^a|b, cab", True, {"values": ["cab", "ab", "b", "zzz"], "pat": r"^a|b"}),
        ("^cat|dog, hotdog", True, {"values": ["hotdog", "cat", "dog", "bird"], "pat": r"^cat|dog"}),
        ("grouped alternation is already anchored", False, {"values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^(?:foo|bar)"}),
        ("no leading anchor, match() anchors anyway", False, {"values": ["xbar", "bar", "foo", "xfoo"], "pat": r"foo|bar"}),
        ("single branch with anchor", False, {"values": ["xbar", "bar", "foo", "xfoo"], "pat": r"^foo"}),
    ]


def observed(p):
    import pandas as pd
    s = pd.Series(p["values"], dtype="string[pyarrow]")
    return [bool(v) for v in s.str.match(p["pat"]).tolist()]


def expected(p):
    # Series.str.match is documented to "determine if each string matches a regular
    # expression" at the start of the string, i.e. the same as Python's re.match:
    # the pattern is anchored at position 0 as a whole, so r"^foo|bar" only matches
    # strings starting with "foo" or "bar".
    return [re.match(p["pat"], v) is not None for v in p["values"]]
