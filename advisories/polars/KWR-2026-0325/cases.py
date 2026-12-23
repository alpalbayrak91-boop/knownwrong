"""A file-backed CSV scan is essential: in-memory lazy tables do not trigger the bug."""


def cases():
    integer_csv = "a,b,c\n1,2,3\n4,5,6"
    null_csv = "a,b,c\n4,,1\n8,2,3\n9,3,4"
    float_csv = "a,b,c\n-2.5,1,0\n0.0,2,1\n3.25,3,2\n8.5,4,3"
    return [
        ("CSV scan, integer values", True,
         {"csv": integer_csv, "alias": "x", "source": "scan"}),
        ("CSV scan, nulls still count as rows", True,
         {"csv": null_csv, "alias": "total_rows", "source": "scan"}),
        ("CSV scan, float values", True,
         {"csv": float_csv, "alias": "n", "source": "scan"}),
        ("Eager table, integer values", False,
         {"csv": integer_csv, "alias": "x", "source": "eager"}),
        ("Eager table, nulls still count as rows", False,
         {"csv": null_csv, "alias": "total_rows", "source": "eager"}),
        ("Eager table, float values", False,
         {"csv": float_csv, "alias": "n", "source": "eager"}),
        ("CSV scan with the default output name", False,
         {"csv": integer_csv, "alias": "len", "source": "scan"}),
    ]


def observed(p):
    import io
    import os
    import tempfile
    import polars as pl

    def run(frame):
        ctx = pl.SQLContext()
        ctx.register("test", frame)
        result = ctx.execute(
            "SELECT COUNT(*) AS " + p["alias"] + " FROM test"
        )
        promised_name = str(result.collect_schema().names()[0])
        collected = result.collect()
        return [
            promised_name,
            str(collected.columns[0]),
            int(collected.item()),
        ]

    if p["source"] == "eager":
        return run(pl.read_csv(io.BytesIO(p["csv"].encode("utf-8"))))

    # The affected path is specifically a file-backed scan_csv, not LazyFrame(...).
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "data.csv")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(p["csv"])
        return run(pl.scan_csv(path))


def expected(p):
    # SQL rule: SELECT expression AS alias names the output column "alias",
    # and COUNT(*) counts every input row, including rows containing NULL.
    # These payloads have one header line and no embedded newlines in fields.
    row_count = len(p["csv"].splitlines()) - 1
    return [p["alias"], p["alias"], row_count]
