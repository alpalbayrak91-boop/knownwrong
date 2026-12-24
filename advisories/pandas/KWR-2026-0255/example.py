import pandas as pd

df = pd.DataFrame({"store": [101, 101, 202], "sales": [20.0, 40.0, 60.0]})
print(df.groupby("store", as_index=False).describe())
