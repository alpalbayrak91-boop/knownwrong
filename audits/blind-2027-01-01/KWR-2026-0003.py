def applies(p):
    has_complex = any(isinstance(v, complex) for row in p['rows'] for v in row)
    default_dt = 'complex128' if has_complex else 'float64'
    dt = p.get('dtype', default_dt)
    return dt in ('complex64', 'complex128') or 'complex' in str(dt)


def workaround(p):
    import numpy as np
    from scipy import linalg, sparse
    dtype_map = {'complex128': np.complex128, 'complex64': np.complex64, 'float64': np.float64, 'float32': np.float32}
    default_dt = 'complex128' if any((isinstance(v, complex) for row in p['rows'] for v in row)) else 'float64'
    dtype = dtype_map[p.get('dtype', default_dt)]
    X_dense = np.array(p['rows'], dtype=dtype)
    X = sparse.csr_matrix(X_dense) if p.get('sparse', False) else X_dense
    if sparse.issparse(X):
        X = X.toarray()
    U, s, _ = linalg.svd(X, full_matrices=False)
    k = p['n_components']
    if p.get('fn', 'randomized_svd') == 'randomized_range_finder':
        Q = U[:, :k]
        proj = Q @ (Q.conj().T @ X_dense)
        return [float(np.linalg.norm(X_dense - proj))]
    return [float(v) for v in s[:k]]
