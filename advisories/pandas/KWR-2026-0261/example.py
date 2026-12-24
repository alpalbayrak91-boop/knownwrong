import pandas as pd

sa = pd.arrays.SparseArray([1.0, 0.0, -1.0, None], fill_value=None)
mask = sa > (sa + 1)
print(sa[mask].to_dense().tolist())
