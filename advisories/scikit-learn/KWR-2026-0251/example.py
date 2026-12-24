from scipy.sparse import csr_matrix
from sklearn.preprocessing import QuantileTransformer

rows = [0, 1, 2] + list(range(11))
cols = [0] * 3 + [1] * 11
vals = [10.0, 20.0, 30.0] + [float(10 + i) for i in range(11)]
X = csr_matrix((vals, (rows, cols)), shape=(200, 2))
qt = QuantileTransformer(n_quantiles=5, subsample=10, ignore_implicit_zeros=True, random_state=0)
print(qt.fit(X).quantiles_[-1])
