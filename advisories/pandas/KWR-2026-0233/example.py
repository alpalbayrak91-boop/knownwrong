import pandas as pd

sales = pd.arrays.SparseArray([10.0, 20.0, 30.0, 40.0, 0.0, 0.0], fill_value=0.0)
target = [30.0, 30.0, 40.0, 10.0, 0.0, 0.0]
mask = sales > target
print(sales[mask].to_dense().tolist())
