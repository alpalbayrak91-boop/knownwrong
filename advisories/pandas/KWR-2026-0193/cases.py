"""A masked take can leave .at writing to a stale cached column in pandas 1.1.1."""


def cases():
    return [
        (
            "separate object blocks, cached column, then mask",
            True,
            {"split": True, "code": ["a"], "key": [0], "new": "A",
             "cache": True, "mask": True},
        ),
        (
            "same trigger with different values",
            True,
            {"split": True, "code": ["x"], "key": [5], "new": "B",
             "cache": True, "mask": True},
        ),
        (
            "same trigger with two selected rows",
            True,
            {"split": True, "code": ["a", "b"], "key": [0, 0], "new": "A",
             "cache": True, "mask": True},
        ),
        (
            "no take when the mask selection is omitted",
            False,
            {"split": True, "code": ["a"], "key": [0], "new": "A",
             "cache": True, "mask": False},
        ),
        (
            "no stale target-column cache",
            False,
            {"split": True, "code": ["a"], "key": [0], "new": "A",
             "cache": False, "mask": True},
        ),
        (
            "ordinary consolidated frame",
            False,
            {"split": False, "code": ["a"], "key": [0], "new": "A",
             "cache": True, "mask": True},
        ),
    ]


def observed(p):
    import pandas as pd

    if p["split"]:
        # Inserting another object column leaves two separate object blocks.
        df = pd.DataFrame({"code": p["code"]})
        df["startdate"] = pd.Series(p["key"], dtype=object)
    else:
        df = pd.DataFrame({"code": p["code"], "startdate": p["key"]})

    if p["cache"]:
        # Public column access populates DataFrame's cached Series for "code".
        df["code"] == p["new"]
    if p["mask"]:
        # This row selection performs the take that exposes the stale cache.
        df[df["startdate"] == p["key"][0]]

    df.at[0, "code"] = p["new"]
    return str(df.to_numpy()[0, 0])


def expected(p):
    # The .at documentation says it can "get or set a single value in a
    # DataFrame or Series". The unconditional write immediately above must
    # therefore be visible in the materialized frame, regardless of caching.
    return p["new"]
