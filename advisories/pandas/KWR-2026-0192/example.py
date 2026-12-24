import pandas as pd

df = pd.DataFrame({"store": [1, 1, 2, 2], "sales": [10, 20, 5, 15]})
print(df.groupby("store").agg({"sales": ["cumsum", "cummax"]}))
