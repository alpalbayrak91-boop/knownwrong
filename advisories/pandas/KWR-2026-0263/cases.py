"""read_csv's pyarrow engine rounds large integers before applying dtype='Int64'."""


def cases():
    return [
        ("pyarrow, missing value, ids above 2**53", True,
         {"csv": "id,label\n9007199254740993,a\n,b\n9007199254740995,c\n",
          "col": "id", "engine": "pyarrow"}),
        # At this magnitude the float64 spacing is four, so both integers round.
        ("pyarrow, missing value, ids above 2**54", True,
         {"csv": "id,label\n18014398509481985,a\n,b\n18014398509481987,c\n",
          "col": "id", "engine": "pyarrow"}),
        # These issue-derived IDs collapse onto the same float64 value.
        ("pyarrow, issue data, ID_DEAL", True,
         {"csv": "ID_DEAL,label\n2023552585717263361,a\n,b\n2023552585717263363,c\n",
          "col": "ID_DEAL", "engine": "pyarrow"}),
        # Without a null, pyarrow can supply an exact int64 column to pandas.
        ("pyarrow, no missing value, large ids", False,
         {"csv": "id,label\n9007199254740993,a\n9007199254740995,b\n",
          "col": "id", "engine": "pyarrow"}),
        # A float64 intermediate is harmless for these exactly representable ids.
        ("pyarrow, missing value, small ids", False,
         {"csv": "id,label\n123456789,a\n,b\n987654321,c\n",
          "col": "id", "engine": "pyarrow"}),
        # 2**53 + 2 is exactly representable despite being above 2**53.
        ("pyarrow, missing value, exactly representable large id", False,
         {"csv": "id,label\n9007199254740994,a\n,b\n",
          "col": "id", "engine": "pyarrow"}),
        # Changing only the engine avoids the affected conversion path.
        ("c engine, missing value, large ids", False,
         {"csv": "id,label\n9007199254740993,a\n,b\n9007199254740995,c\n",
          "col": "id", "engine": "c"}),
    ]


def observed(p):
    from io import StringIO
    import pandas

    df = pandas.read_csv(
        StringIO(p["csv"]),
        engine=p["engine"],
        dtype={p["col"]: "Int64"},
    )
    # Convert directly from the nullable integer values, never through float.
    return [None if pandas.isna(value) else int(value)
            for value in df[p["col"]].tolist()]


def expected(p):
    # The explicitly requested nullable Int64 dtype can hold every value exactly.
    # Thus the decimal CSV text is ground truth, an empty field is missing, and
    # stdlib int() performs the conversion without a lossy float64 intermediate.
    result = []
    for line in p["csv"].splitlines()[1:]:
        field = line.split(",", 1)[0]
        result.append(None if field == "" else int(field))
    return result
