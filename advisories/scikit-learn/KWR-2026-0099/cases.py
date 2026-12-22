"""KernelPCA retains rounding-noise eigencomponents for rank-deficient float32 data."""
import math


def cases():
    # The same 30-sample, rank-3 data exercise the automatic and explicit dense
    # eigensolver paths. Changing only the dtype gives the near misses.
    return [
        ("float32, automatic solver", True,
         {"dtype": "float32", "solver": "auto", "copy": True}),
        ("float32, explicit dense solver", True,
         {"dtype": "float32", "solver": "dense", "copy": True}),
        ("float32, input copying disabled", True,
         {"dtype": "float32", "solver": "auto", "copy": False}),
        ("float64, automatic solver", False,
         {"dtype": "float64", "solver": "auto", "copy": True}),
        ("float64, explicit dense solver", False,
         {"dtype": "float64", "solver": "dense", "copy": True}),
        ("float64, input copying disabled", False,
         {"dtype": "float64", "solver": "auto", "copy": False}),
    ]


def _data():
    # Two tight deterministic clusters in three dimensions. Their nonlinear
    # coordinates avoid accidental collinearity while requiring no RNG.
    points = []
    for i in range(30):
        cluster = 0.0 if i < 15 else 1.0
        j = i % 15
        points.append([
            cluster + 0.01 * math.sin(j + 1.0),
            cluster + 0.01 * math.cos(j + 1.0),
            cluster + 0.01 * math.sin(2.0 * j + 1.0),
        ])
    return points


def _standardized(rows):
    n = len(rows)
    means = [sum(row[j] for row in rows) / n for j in range(3)]
    scales = [
        math.sqrt(sum((row[j] - means[j]) ** 2 for row in rows) / n)
        for j in range(3)
    ]
    return [
        [(row[j] - means[j]) / scales[j] for j in range(3)]
        for row in rows
    ]


def _rank(rows):
    # Rank by Gaussian elimination with partial pivoting. The standardized
    # data are well conditioned, so this tolerance only identifies exact
    # numerical dependencies, not small but genuine feature directions.
    a = [row[:] for row in rows]
    rank = 0
    tolerance = 1e-9
    for column in range(3):
        pivot = max(range(rank, len(a)), key=lambda i: abs(a[i][column]))
        if abs(a[pivot][column]) <= tolerance:
            continue
        a[rank], a[pivot] = a[pivot], a[rank]
        for i in range(rank + 1, len(a)):
            factor = a[i][column] / a[rank][column]
            for j in range(column, 3):
                a[i][j] -= factor * a[rank][j]
        rank += 1
    return rank


def observed(p):
    import numpy as np
    from sklearn.decomposition import KernelPCA

    X = np.array(_data(), dtype=p["dtype"])
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    X = X - X.min()
    model = KernelPCA(
        n_components=None,
        kernel="linear",
        eigen_solver=p["solver"],
        copy_X=p["copy"],
    )
    return int(model.fit_transform(X).shape[1])


def expected(p):
    # The n_components documentation says: "If None, all non-zero components
    # are kept." For a linear kernel, the centered kernel is Xc @ Xc.T, whose
    # number of nonzero eigenvalues equals rank(Xc). Standardization centers
    # and independently scales the columns, preserving that rank; the final
    # scalar shift in observed() is removed again by kernel centering.
    return _rank(_standardized(_data()))
