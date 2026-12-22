"""QuantileTransformer fits zero quantiles when sparse nonzero subsampling is empty."""


def cases():
    # Stored values are constant within each column, making the correct maximum
    # independent of which nonempty subsample is drawn.
    return [
        ("empty nonzero subsample", True,
         {"n_rows": 111, "nnz": [3, 11], "values": [2.0, 7.0],
          "subsample": 10, "ignore": True}),
        ("empty nonzero subsample, larger matrix", True,
         {"n_rows": 1000, "nnz": [5, 40], "values": [3.0, 9.0],
          "subsample": 20, "ignore": True}),
        ("empty nonzero subsample, three columns", True,
         {"n_rows": 2000, "nnz": [10, 60, 15], "values": [1.0, 5.0, 8.0],
          "subsample": 30, "ignore": True}),
        # Near misses: each changes one part of the trigger condition.
        ("nnz equals subsample", False,
         {"n_rows": 111, "nnz": [3, 10], "values": [2.0, 7.0],
          "subsample": 10, "ignore": True}),
        ("one-element subsample at boundary", False,
         {"n_rows": 110, "nnz": [3, 11], "values": [2.0, 7.0],
          "subsample": 10, "ignore": True}),
        ("implicit zeros retained", False,
         {"n_rows": 110, "nnz": [3, 11], "values": [2.0, 7.0],
          "subsample": 10, "ignore": False}),
    ]


def _matrix(p):
    from scipy.sparse import csc_matrix
    rows, cols, data = [], [], []
    for j, (count, value) in enumerate(zip(p["nnz"], p["values"])):
        rows.extend(range(count))
        cols.extend([j] * count)
        data.extend([float(value)] * count)
    return csc_matrix(
        (data, (rows, cols)), shape=(p["n_rows"], len(p["nnz"]))
    )


def observed(p):
    from sklearn.preprocessing import QuantileTransformer
    qt = QuantileTransformer(
        n_quantiles=10,
        subsample=p["subsample"],
        ignore_implicit_zeros=p["ignore"],
        random_state=0,
    )
    qt.fit(_matrix(p))
    # The last row contains the fitted 100th percentile of each column.
    return [float(value) for value in qt.quantiles_[-1]]


def expected(p):
    # The documentation says that with ignore_implicit_zeros=True "the sparse
    # entries (i.e. zeros) are discarded from the quantiles computation"; with
    # False, those zeros are values in the computation. Build each conceptual
    # column and compute its 100th percentile, namely its maximum. Stored values
    # are constant and positive, so every nonempty subsample used in these cases
    # has the same maximum; retaining implicit zeros cannot raise that maximum.
    result = []
    for count, value in zip(p["nnz"], p["values"]):
        column = [float(value)] * count
        if not p["ignore"]:
            column.extend([0.0] * (p["n_rows"] - count))
        result.append(float(max(column)))
    return result
