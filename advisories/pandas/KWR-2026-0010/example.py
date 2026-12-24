import pandas as pd

pairs = pd.Series([("us", float("nan")), ("eu", 1.0)], dtype=object)
target = [("us", float("nan"))]
print(pairs.isin(target).tolist())
