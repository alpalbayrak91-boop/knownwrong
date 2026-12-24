import pandas as pd

df = pd.DataFrame({"a": [1, 2], "b": [3, 4]}, index=["row1", "row2"])
print(df.sort_index(axis=1, ignore_index=True))
