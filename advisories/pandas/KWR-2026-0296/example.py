import pandas as pd

idx = pd.MultiIndex.from_tuples([("north", 2024), ("south", 2025)], names=["region", "year"])
sales = pd.Series([120, 185], index=idx)
print(sales[idx == ("south", 2025)])
