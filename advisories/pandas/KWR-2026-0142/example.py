import pandas as pd

ids = pd.Series([1378774140726870442, 1378774140726870999], dtype="uint64")
print(ids.isin([1378774140726870528]).tolist())
