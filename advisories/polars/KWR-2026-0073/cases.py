"""A lazy join confuses a suffixed right column with the right join key of the same name."""


def cases():
    left = {"id": [1, 2, 3], "name": ["ann", "bob", "cy"]}
    colliding = {"id": [7, 8, 9], "id_right": [1, 2, 7], "score": [5, 6, 0]}
    # Here right id still becomes id_right, but that name is not the right join key.
    plain = {"id": [7, 8, 9], "key": [1, 2, 7], "score": [5, 6, 0]}

    def payload(right, right_on, op):
        return {
            "left": left,
            "right": right,
            "left_on": "id",
            "right_on": right_on,
            "target": "id_right",
            "value": 7,
            "op": op,
        }

    return [
        ("collect, suffixed id collides with right key", True,
         payload(colliding, "id_right", "collect")),
        ("select, suffixed id collides with right key", True,
         payload(colliding, "id_right", "select")),
        ("filter, suffixed id collides with right key", True,
         payload(colliding, "id_right", "filter")),
        ("collect, suffixed name differs from right key", False,
         payload(plain, "key", "collect")),
        ("select, suffixed name differs from right key", False,
         payload(plain, "key", "select")),
        ("filter, suffixed name differs from right key", False,
         payload(plain, "key", "filter")),
    ]


def expected(p):
    # An inner join emits every matching pair. With differently named join keys,
    # the right key is omitted from the value columns. Polars documents suffix as
    # "Suffix to append to columns with a duplicate name"; its default is "_right".
    left, right = p["left"], p["right"]
    lk, rk = p["left_on"], p["right_on"]
    right_values = [c for c in right if c != rk]
    names = list(left) + [
        c + "_right" if c in left else c for c in right_values
    ]

    rows = []
    for i, left_key in enumerate(left[lk]):
        for j, right_key in enumerate(right[rk]):
            if left_key == right_key:
                rows.append(
                    [left[c][i] for c in left]
                    + [right[c][j] for c in right_values]
                )

    target = names.index(p["target"])
    if p["op"] == "select":
        rows = [[row[target]] for row in rows]
    elif p["op"] == "filter":
        rows = [row for row in rows if row[target] == p["value"]]
    return sorted(rows)  # Join row order is not part of the result being tested.


def observed(p):
    import polars as pl

    left = pl.LazyFrame(p["left"])
    right = pl.LazyFrame(p["right"])
    query = left.join(
        right, left_on=p["left_on"], right_on=p["right_on"]
    )
    if p["op"] == "collect":
        frame = query.collect()
    elif p["op"] == "select":
        frame = query.select(p["target"]).collect()
    else:
        frame = query.filter(
            pl.col(p["target"]) == p["value"]
        ).collect()
    return sorted([list(row) for row in frame.rows()])
