import pandas as pd

q1 = pd.DataFrame({("sales", ""): [120, 150, 90]}, index=["north", "south", "west"])
q2 = pd.DataFrame({("cost", ""): [80, 95, 60]}, index=["north", "south", "west"])
report = q1.join(q2)
print(list(report.columns))
