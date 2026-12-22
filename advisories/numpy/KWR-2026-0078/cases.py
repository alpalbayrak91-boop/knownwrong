"""numpy.matmul(a, b, order="F") returns uninitialized batched results in numpy 2.3.0."""


def nested_arange(shape, start=0.0):
    """Equivalent to float arange followed by reshape, returned as plain lists."""
    if len(shape) == 1:
        return [start + i for i in range(shape[0])]
    block = 1
    for n in shape[1:]:
        block *= n
    return [nested_arange(shape[1:], start + i * block) for i in range(shape[0])]


def cases():
    small_a = [[[1.0, 2.0], [3.0, 4.0]], [[5.0, 6.0], [7.0, 8.0]]]
    small_b = [[[1.0, 0.0], [0.0, 1.0]], [[2.0, 1.0], [1.0, 3.0]]]
    return [
        ("issue example: four non-square batches, order F", True,
         {"a": nested_arange((4, 2, 3)), "b": nested_arange((4, 3, 5)), "order": "F"}),
        ("two batches, order F", True,
         {"a": small_a, "b": small_b, "order": "F"}),
        ("three batches, order F", True,
         {"a": [[[1.0, 0.0], [0.0, 1.0]],
                [[2.0, 0.0], [0.0, 2.0]],
                [[1.0, 1.0], [1.0, 0.0]]],
          "b": [[[1.0, 2.0], [3.0, 4.0]],
                [[1.0, 0.0], [0.0, 1.0]],
                [[0.0, 1.0], [1.0, 0.0]]],
          "order": "F"}),
        ("same two batches, order C", False,
         {"a": small_a, "b": small_b, "order": "C"}),
        ("single 2-D product, order F", False,
         {"a": [[1.0, 2.0], [3.0, 4.0]],
          "b": [[1.0, 0.0], [0.0, 1.0]], "order": "F"}),
        ("same two batches, order K", False,
         {"a": small_a, "b": small_b, "order": "K"}),
        ("only one batch, order F", False,
         {"a": [[[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]],
          "b": [[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]], "order": "F"}),
    ]


def observed(p):
    import numpy as np
    a = np.array(p["a"], dtype=np.float64)
    b = np.array(p["b"], dtype=np.float64)
    return np.matmul(a, b, order=p["order"]).tolist()


def expected(p):
    # matmul documents "Matrix product of two arrays" and treats N-D operands as
    # "a stack of matrices residing in the last two indexes". The order argument
    # controls only output memory layout, so every batch is an ordinary matrix product.
    a, b = p["a"], p["b"]
    batched = isinstance(a[0][0], list)
    if not batched:
        a, b = [a], [b]
    out = []
    for ai, bi in zip(a, b):
        rows = []
        for r in range(len(ai)):
            rows.append([sum(ai[r][k] * bi[k][c] for k in range(len(bi)))
                         for c in range(len(bi[0]))])
        out.append(rows)
    return out if batched else out[0]
