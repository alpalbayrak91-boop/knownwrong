import pandas as pd

s = pd.Series([10, 20, 30], index=[3, 3, 3])
print(s.truncate(before=1, after=5).tolist())
