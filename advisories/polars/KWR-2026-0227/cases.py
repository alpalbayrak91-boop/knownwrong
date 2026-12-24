"""polars 1.15.0: str.starts_with reads 4 bytes past prefix.as_bytes() on
non-inline string views (>12 UTF-8 bytes) when the prefix is under 4 UTF-8 bytes."""


def cases():
    return [
        (
            "one-byte prefix, issue example",
            True,
            {"values": ["P 17:00", "P 17:00-20:00", "P 20:00"], "prefix": "P"},
        ),
        (
            "empty prefix, 13-byte value",
            True,
            {"values": ["abcdefghijklm", "short"], "prefix": ""},
        ),
        (
            "two-byte prefix, 13-byte value",
            True,
            {"values": ["ab12345678901", "ab", "xy12345678901"], "prefix": "ab"},
        ),
        (
            "three-byte UTF-8 char prefix, 13-byte value",
            True,
            {"values": ["\u4e2d" + "x" * 10, "\u4e2d"], "prefix": "\u4e2d"},
        ),
        (
            "ASCII prefix, multibyte value over 12 bytes",
            True,
            {"values": ["a" + "\u00e9" * 6, "a\u00e9"], "prefix": "a", "api": "series"},
        ),
        (
            "one-row column prefix under 4 bytes",
            True,
            {"values": ["abc1234567890"], "prefixes": ["abc"], "api": "column"},
        ),
        (
            "multi-row column prefix does not broadcast",
            False,
            {"values": ["abc1234567890", "abc"], "prefixes": ["abc", "abc"], "api": "column"},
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
            "four-byte UTF-8 prefix from two characters",
            False,
            {"values": ["\u00e9\u00e9" + "x" * 9], "prefix": "\u00e9\u00e9"},
        ),
        (
            "ASCII prefix, multibyte value of exactly 12 bytes",
            False,
            {"values": ["ab" + "\u00e9" * 5], "prefix": "ab"},
        ),
        (
            "long value does not start with the prefix",
            False,
            {"values": ["X 17:00-20:00", "P 20:00"], "prefix": "P"},
        ),
    ]


def observed(p):
    import polars as pl

    api = p.get("api", "expr")
    if api == "series":
        return pl.Series("a", p["values"], dtype=pl.String).str.starts_with(p["prefix"]).to_list()
    if api == "column":
        df = pl.DataFrame({"a": p["values"], "p": p["prefixes"]}, schema={"a": pl.String, "p": pl.String})
        return df.select(pl.col("a").str.starts_with(pl.col("p")))["a"].to_list()
    df = pl.DataFrame({"a": p["values"]}, schema={"a": pl.String})
    return df.select(pl.col("a").str.starts_with(p["prefix"]))["a"].to_list()


def expected(p):
    # The documented predicate is true when a non-null string begins with prefix,
    # matching Python's str.startswith, and null when either input is null.
    if p.get("api") == "column":
        return [
            None if (s is None or pref is None) else s.startswith(pref)
            for s, pref in zip(p["values"], p["prefixes"])
        ]
    prefix = p["prefix"]
    return [None if s is None else s.startswith(prefix) for s in p["values"]]
