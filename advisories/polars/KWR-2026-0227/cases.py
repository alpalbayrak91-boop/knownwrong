"""polars 1.15.0: str.starts_with rejects matching strings longer than 12 bytes
when the literal prefix is shorter than four bytes."""


def cases():
    return [
        (
            "one-byte prefix, issue example",
            True,
            {"values": ["P 17:00", "P 17:00-20:00", "P 20:00"], "prefix": "P"},
        ),
        (
            "two-byte prefix, 13-byte value",
            True,
            {"values": ["ab12345678901", "ab", "xy12345678901"], "prefix": "ab"},
        ),
        (
            "three-byte prefix, 13-byte value",
            True,
            {"values": ["abc1234567890", "abc", "ab1234567890"], "prefix": "abc"},
        ),
        (
            "one-byte prefix, 12-byte boundary",
            False,
            {"values": ["P12345678901", "P 17:00", "P 20:00"], "prefix": "P"},
        ),
        (
            "four-byte prefix, long value",
            False,
            {"values": ["P 17:00", "P 17:00-20:00", "P 20:00"], "prefix": "P 17"},
        ),
        (
            "long value does not start with the prefix",
            False,
            {"values": ["X 17:00-20:00", "P 20:00"], "prefix": "P"},
        ),
    ]


def observed(p):
    import polars as pl

    df = pl.DataFrame({"a": p["values"]})
    return df.select(pl.col("a").str.starts_with(p["prefix"]))["a"].to_list()


def expected(p):
    # The documented predicate is true exactly when the value begins with prefix,
    # which is the same rule implemented by Python's str.startswith.
    prefix = p["prefix"]
    return [s.startswith(prefix) for s in p["values"]]
