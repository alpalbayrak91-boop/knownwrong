import pandas as pd

df = pd.DataFrame({"store_id": [1, 1, 2, 2, 3, 3], "sales": [10, 14, 20, 24, 30, 34]})
print(df.groupby("store_id", as_index=False).std())
