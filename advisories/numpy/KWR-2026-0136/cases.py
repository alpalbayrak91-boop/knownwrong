"""np.unravel_index reuses coordinates in later iterator buffers for large
(N, 1) index arrays (numpy 2.3.0 through 2.5.1)."""

# Position 8192, the first position in the second 8192-element buffer, is
# still correct.  Later positions in that buffer repeat its coordinate, and
# the pattern recurs in subsequent buffers.
SHAPE = (1000, 1000)
BOUNDARY = 8192


def cases():
    return [
        ("(N,1), first entry after the buffer-start entry", True,
         {"shape": SHAPE, "n": BOUNDARY + 2, "pos": BOUNDARY + 1,
          "layout": "2d1"}),
        ("(N,1), later entry in the second buffer", True,
         {"shape": SHAPE, "n": BOUNDARY + 5, "pos": BOUNDARY + 4,
          "layout": "2d1"}),
        ("(N,1), later entry in the third buffer", True,
         {"shape": SHAPE, "n": 2 * BOUNDARY + 3,
          "pos": 2 * BOUNDARY + 2, "layout": "2d1"}),
        ("(N,1), last entry entirely inside the first buffer", False,
         {"shape": SHAPE, "n": BOUNDARY, "pos": BOUNDARY - 1,
          "layout": "2d1"}),
        ("(N,1), first entry of the second buffer", False,
         {"shape": SHAPE, "n": BOUNDARY + 1, "pos": BOUNDARY,
          "layout": "2d1"}),
        ("1-D input crossing the boundary", False,
         {"shape": SHAPE, "n": BOUNDARY + 5, "pos": BOUNDARY + 4,
          "layout": "1d"}),
        ("(N,2) input crossing the boundary", False,
         {"shape": SHAPE, "n": BOUNDARY + 5, "pos": BOUNDARY + 4,
          "layout": "2d2"}),
    ]


def observed(p):
    import numpy as np

    n, pos = p["n"], p["pos"]
    flat = np.arange(n, dtype=np.intp)
    layout = p["layout"]
    if layout == "2d1":
        indices = flat[:, None].copy()
    elif layout == "2d2":
        indices = np.stack([flat, flat], axis=1)
    else:
        indices = flat

    rows, cols = np.unravel_index(indices, p["shape"])
    if layout == "1d":
        return [int(rows[pos]), int(cols[pos])]
    return [int(rows[pos, 0]), int(cols[pos, 0])]


def expected(p):
    # The documentation says unravel_index "Converts a flat index or array of
    # flat indices into a tuple of coordinate arrays."  With default C order
    # and shape (rows, cols), flat index i maps to (i // cols, i % cols).
    # Each input starts as arange(n), so the sampled flat value equals pos.
    i = p["pos"]
    cols = p["shape"][1]
    return [i // cols, i % cols]
