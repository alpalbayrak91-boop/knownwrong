"""polars list.set_intersection returns the left list for list[str] when the right operand is broadcast."""


def cases():
    return [
        ("string overlap, right broadcast from filtered self cross join", True,
         {"layout": "cross",
          "left": ["seq1", "seq2", "seq3"],
          "right": ["seq2", "seq3", "seq4"]}),
        ("disjoint strings, right broadcast from filtered self cross join", True,
         {"layout": "cross",
          "left": ["seq1", "seq2"],
          "right": ["seq3", "seq4"]}),
        ("one shared string, right broadcast from filtered self cross join", True,
         {"layout": "cross",
          "left": ["seq1", "seq2", "seq3"],
          "right": ["seq2"]}),
        ("integer lists, right broadcast from filtered self cross join", False,
         {"layout": "cross",
          "left": [1, 2, 3],
          "right": [2, 3, 4]}),
        ("string lists, right side not broadcast (two rows, no cross join)", False,
         {"layout": "direct",
          "left": ["seq1", "seq2", "seq3"],
          "right": ["seq2", "seq3", "seq4"]}),
        ("disjoint string lists, right side not broadcast", False,
         {"layout": "direct",
          "left": ["seq1", "seq2"],
          "right": ["seq3", "seq4"]}),
    ]


def observed(p):
    import polars as pl

    if p["layout"] == "direct":
        # Two rows, right side is a full column, not broadcast.
        pairs = pl.DataFrame(
            {"sequence_set": [p["left"], p["left"]],
             "sequence_set_2": [p["right"], p["right"]]}
        )
    else:
        # The issue's layout: four cross-joined rows are filtered to the
        # single file_a/file_b pair, leaving a one-row right side.
        df = pl.DataFrame(
            {
                "filename": ["file_a", "file_b"],
                "sequence_set": [p["left"], p["right"]],
            }
        )
        pairs = df.join(df, how="cross", suffix="_2").filter(
            pl.col("filename") < pl.col("filename_2")
        )

    intersection = pl.col("sequence_set").list.set_intersection(
        pl.col("sequence_set_2")
    )
    return pairs.with_columns(intersection.alias("out"))["out"][0].to_list()


def expected(p):
    # The documentation says "Compute the SET INTERSECTION between the elements
    # in this list and the elements of `other`." Every case list is
    # duplicate-free, so scanning the left list gives exactly the shared values,
    # in the left-to-right order returned by the operation.
    return [x for x in p["left"] if x in p["right"]]
