import pandas as pd

rev = pd.DataFrame({"revenue": [30, 20, 10]}, index=[3, 2, 1])
cost = pd.DataFrame({"cost": [15, 5]}, index=[3, 1])
tax = pd.DataFrame({"tax": [3, 1]}, index=[3, 1])
summary = rev.join([cost, tax], how="outer")
print(summary.index.tolist())
