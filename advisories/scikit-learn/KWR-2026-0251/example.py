import numpy as np
from scipy import sparse
from sklearn.preprocessing import QuantileTransformer

rows = list(range(12))
cols = [0] * 12
vals = np.linspace(10.0, 21.0, 12)
X = sparse.csc_matrix((vals, (rows, cols)), shape=(200, 1))
qt = QuantileTransformer(n_quantiles=5, subsample=10, ignore_implicit_zeros=True, random_state=0).fit(X)
print(qt.quantiles_.ravel().tolist())
