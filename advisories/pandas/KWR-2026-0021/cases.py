"""pandas 1.5.x: inner DataFrame.join truncates repeated StringDtype matches."""


def cases():
    return [
        ("string dtype, 2 matches", True,
         {"left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]],
          "right": [["a1", "c1"]], "dtype": "string"}),
        ("string dtype, 3 matches", True,
         {"left": [["a1", "b1"], ["a1", "b2"], ["a1", "b3"]],
          "right": [["a1", "c1"]], "dtype": "string"}),
        ("string dtype, two right keys", True,
         {"left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]],
          "right": [["a1", "c1"], ["a2", "c2"]], "dtype": "string"}),
        ("object dtype, 2 matches", False,
         {"left": [["a1", "b1"], ["a1", "b2"], ["a2", "b3"]],
          "right": [["a1", "c1"]], "dtype": "object"}),
        ("string dtype, single match", False,
         {"left": [["a1", "b1"], ["a2", "b2"]],
          "right": [["a1", "c1"]], "dtype": "string"}),
        ("string dtype, no match", False,
         {"left": [["a1", "b1"], ["a2", "b2"]],
          "right": [["a9", "c1"]], "dtype": "string"}),
    ]


def observed(p):
    import pandas as pd

    dtype = pd.StringDtype() if p["dtype"] == "string" else object
    x = pd.DataFrame({"a": [r[0] for r in p["left"]],
                      "b": [r[1] for r in p["left"]]},
                     dtype=dtype).set_index(["a", "b"])
    y = pd.DataFrame({"a": [r[0] for r in p["right"]],
                      "c": [r[1] for r in p["right"]]},
                     dtype=dtype).set_index(["a", "c"])

    # Use the DataFrame API from the report. Counting rows also avoids
    # materialising tuples from the malformed index returned by affected releases.
    joined = x.join(y, how="inner")
    return len(joined)


def expected(p):
    # An inner join is a SQL-style join on the intersection of keys. Only level
    # "a" overlaps here, so every left row pairs with every right row having the
    # same a; repeated matches must not be collapsed.
    return sum(
        la == ra
        for la, lb in p["left"]
        for ra, rc in p["right"]
    )
