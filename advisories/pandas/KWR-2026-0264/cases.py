"""Cached uniqueness and monotonicity flags leak into slices of a pandas Index (GH#57911)."""


def cases():
    return [
        ("is_unique, primed non-unique int slice", True,
         {"values": [1, 1, 2, 3, 4], "dtype": "int64", "start": 2, "stop": None, "step": 1,
          "prime": "is_unique", "check": "is_unique", "do_copy": False}),
        ("is_monotonic_decreasing, constant slice of increasing index", True,
         {"values": [1, 2, 3, 3], "dtype": "int64", "start": 2, "stop": None, "step": 1,
          "prime": "is_monotonic_increasing", "check": "is_monotonic_decreasing", "do_copy": False}),
        ("is_unique, primed nullable Int64 slice with copy", True,
         {"values": [1, 1, 2, 3], "dtype": "Int64", "start": 2, "stop": None, "step": 1,
          "prime": "is_unique", "check": "is_unique", "do_copy": True}),
        ("is_unique, unprimed parent is unaffected", False,
         {"values": [1, 1, 2, 3, 4], "dtype": "int64", "start": 2, "stop": None, "step": 1,
          "prime": None, "check": "is_unique", "do_copy": False}),
        ("is_unique, slice still has duplicates", False,
         {"values": [1, 1, 2, 2, 3], "dtype": "int64", "start": 2, "stop": None, "step": 1,
          "prime": "is_unique", "check": "is_unique", "do_copy": False}),
        ("is_monotonic_decreasing, non-constant increasing slice", False,
         {"values": [1, 2, 3, 3], "dtype": "int64", "start": 1, "stop": None, "step": 1,
          "prime": "is_monotonic_decreasing", "check": "is_monotonic_decreasing", "do_copy": False}),
    ]


def observed(p):
    import pandas as pd

    idx = pd.Index(p["values"], dtype=p["dtype"])
    if p["prime"]:
        bool(getattr(idx, p["prime"]))
    sub = idx[slice(p["start"], p["stop"], p["step"])]
    if p["do_copy"]:
        sub = sub.copy()
    return bool(getattr(sub, p["check"]))


def expected(p):
    sub = p["values"][slice(p["start"], p["stop"], p["step"])]
    check = p["check"]
    if check == "is_unique":
        return len(sub) == len(set(sub))
    if check == "is_monotonic_increasing":
        return all(sub[i] <= sub[i + 1] for i in range(len(sub) - 1))
    return all(sub[i] >= sub[i + 1] for i in range(len(sub) - 1))
