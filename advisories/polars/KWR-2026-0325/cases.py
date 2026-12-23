"""File-backed CSV scans lose SQL COUNT(*) aliases; compare labels, not counts."""


def cases():
    integer_csv = "a,b,c\n1,2,3\n4,5,6"
    null_csv = "a,b,c\n4,,1\n8,2,3\n9,3,4"
    float_csv = "a,b,c\n-2.5,1,0\n0.0,2,1\n3.25,3,2\n8.5,4,3"
    return [
        ("CSV scan, integer values", True,
         {"csv": integer_csv, "alias": "x", "source": "scan"}),
        ("CSV scan, nulls in input", True,
         {"csv": null_csv, "alias": "total_rows", "source": "scan"}),
        ("CSV scan, float values", True,
         {"csv": float_csv, "alias": "n", "source": "scan"}),
        ("Eager table, integer values", False,
         {"csv": integer_csv, "alias": "x", "source": "eager"}),
        ("Eager table, nulls in input", False,
         {"csv": null_csv, "alias": "total_rows", "source": "eager"}),
        ("Eager table, float values", False,
         {"csv": float_csv, "alias": "n", "source": "eager"}),
        ("CSV scan, alias is the fallback name", False,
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
        collected_name = str(result.collect().columns[0])
        # Only labels are under test. Unrelated COUNT(*) value and shape
        # defects in other releases must not mask this schema mismatch.
        return [promised_name, collected_name]

    if p["source"] == "eager":
        return run(pl.read_csv(io.BytesIO(p["csv"].encode("utf-8"))))

    # The affected path is specifically a file-backed scan_csv, not an
    # in-memory DataFrame or a LazyFrame constructed directly from data.
    with tempfile.TemporaryDirectory() as directory:
        path = os.path.join(directory, "data.csv")
        with open(path, "w", encoding="utf-8") as stream:
            stream.write(p["csv"])
        return run(pl.scan_csv(path))


def expected(p):
    # SQL rule: SELECT expression AS alias names the output column "alias".
    # Both the promised schema and the collected frame must use that alias,
    # regardless of the input values or whether the table is eager or scanned.
    return [p["alias"], p["alias"]]
