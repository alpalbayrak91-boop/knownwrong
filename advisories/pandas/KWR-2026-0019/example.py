import pandas as pd

idx = pd.MultiIndex.from_tuples([("north", 2019), ("north", 2020), ("south", 2019)])
sales = pd.DataFrame({"revenue": [100, 120, 80]}, index=idx)
sales.loc[("north", [2020, 2019]), "revenue"] = [150, 95]
print(sales)
