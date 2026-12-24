import pandas as pd
from scipy.sparse import csc_matrix

# User-item count matrix with an explicitly stored 0 before a nonzero in column 1
mat = csc_matrix(([0.0, 4.0, 2.0], ([0, 2, 1], [1, 1, 0])), shape=(3, 2))
df = pd.DataFrame.sparse.from_spmatrix(mat)
print(df.sparse.to_dense())
