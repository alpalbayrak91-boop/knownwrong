import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3.0, 4.0], "c": [5, 6]})
print(df.rolling(2, axis=1).sum())
