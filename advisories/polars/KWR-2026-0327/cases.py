"""Parallel polars.read_csv can split records at newlines inside quoted fields."""

import hashlib


HEADER = "Name;Address;Email;Number\n"


def _records(p):
    # Zero-padded identifiers make the records fixed-width. Long first address
    # lines make parallel chunk targets land inside quoted fields, before the
    # embedded newline, for a wide range of thread counts.
    records = []
    for i in range(p["rows"]):
        tag = "%08d" % i
        ending = "\nEND" if p["multiline"] else " END"
        if p["multiline"] and p["newline_first"]:
            # Near miss: a chunk target in the long padding now comes after
            # the quoted newline, so the next newline ends the whole record.
            address = "A" + tag + ":" + ending + "x" * p["pad"]
        else:
            address = "A" + tag + ":" + "x" * p["pad"] + ending
        records.append(
            ("Name " + tag, address, "user" + tag + "@example.com", i)
        )
    return records


def _csv_bytes(p):
    lines = [HEADER]
    for name, address, email, number in _records(p):
        # Formatting the integer separately keeps every CSV record fixed-width.
        lines.append(
            '"%s";"%s";"%s";"%08d"\n' % (name, address, email, number)
        )
    return "".join(lines).encode("utf-8")


def _digest(rows):
    # Compare every value in every row without returning megabytes of evidence.
    return hashlib.sha256(repr(rows).encode("utf-8")).hexdigest()


def cases():
    return [
        (
            "parallel chunks meet 2 KB quoted first lines",
            True,
            {"rows": 2003, "pad": 2048, "multiline": True,
             "newline_first": False, "ignore_errors": True,
             "low_memory": False},
        ),
        (
            "parallel chunks meet 4 KB quoted first lines",
            True,
            {"rows": 2003, "pad": 4096, "multiline": True,
             "newline_first": False, "ignore_errors": True,
             "low_memory": False},
        ),
        (
            "parallel chunks meet 8 KB quoted first lines",
            True,
            {"rows": 2003, "pad": 8192, "multiline": True,
             "newline_first": False, "ignore_errors": True,
             "low_memory": False},
        ),
        (
            "quoted newline precedes the long padding",
            False,
            {"rows": 2003, "pad": 2048, "multiline": True,
             "newline_first": True, "ignore_errors": True,
             "low_memory": False},
        ),
        (
            "same large fixed-width file without embedded newlines",
            False,
            {"rows": 2003, "pad": 2048, "multiline": False,
             "newline_first": False, "ignore_errors": True,
             "low_memory": False},
        ),
        (
            "quoted newlines in an input too small to chunk",
            False,
            {"rows": 3, "pad": 64, "multiline": True,
             "newline_first": False, "ignore_errors": True,
             "low_memory": False},
        ),
    ]


def observed(p):
    import polars as pl

    df = pl.read_csv(
        _csv_bytes(p),
        separator=";",
        ignore_errors=p["ignore_errors"],
        low_memory=p["low_memory"],
        schema_overrides={
            "Name": pl.Utf8,
            "Address": pl.Utf8,
            "Email": pl.Utf8,
            "Number": pl.Int64,
        },
    )
    return {"height": int(df.height), "digest": _digest(df.rows())}


def expected(p):
    # RFC 4180 section 2.6: "Fields containing line breaks (CRLF), double
    # quotes, and commas should be enclosed in double-quotes." Therefore the
    # newline in Address is field data, not a record separator, and each
    # generated record must produce exactly one unchanged row.
    records = _records(p)
    return {"height": len(records), "digest": _digest(records)}
