import pandas as pd

idx = pd.Index([1, 1, 2, 3])
_ = idx.is_unique
print(idx[1:].is_unique)
