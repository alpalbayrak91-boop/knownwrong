def _centered_rank(X, thresh=1e-6):
    n = len(X)
    if n == 0:
        return 0
    d = len(X[0])
    means = [sum(X[i][j] for i in range(n)) / n for j in range(d)]
    mat = [[float(X[i][j]) - means[j] for j in range(d)] for i in range(n)]
    rank = 0
    for col in range(d):
        pivot = None
        max_val = thresh
        for row in range(rank, n):
            val = abs(mat[row][col])
            if val > max_val:
                max_val = val
                pivot = row
        if pivot is None:
            continue
        mat[rank], mat[pivot] = mat[pivot], mat[rank]
        pv = mat[rank][col]
        for row in range(rank + 1, n):
            factor = mat[row][col] / pv
            if factor != 0.0:
                for c in range(col, d):
                    mat[row][c] -= factor * mat[rank][c]
        rank += 1
        if rank == n:
            break
    return rank


def applies(p):
    if p['dtype'] != 'float32':
        return False
    n = len(p['X'])
    rank = _centered_rank(p['X'], thresh=1e-6)
    if rank >= n:
        return False
    nc = p['n_components']
    if nc is None:
        return True
    return bool(p['remove_zero_eig']) and nc > rank


def workaround(p):
    import numpy as np
    from sklearn.decomposition import KernelPCA

    X = np.array(p['X'], dtype=np.float64)
    if p['kernel'] == 'precomputed':
        X = X @ X.T
    model = KernelPCA(
        n_components=p['n_components'],
        kernel=p['kernel'],
        eigen_solver=p['solver'],
        remove_zero_eig=p['remove_zero_eig'],
        copy_X=p['copy'],
        random_state=0,
    )
    fn = p['fn']
    if fn == 'fit_transform':
        return int(model.fit_transform(X).shape[1])
    model.fit(X)
    if fn == 'transform':
        return int(model.transform(X[:2]).shape[1])
    lam = model.eigenvalues_ if hasattr(model, 'eigenvalues_') else model.lambdas_
    return int(len(lam))
