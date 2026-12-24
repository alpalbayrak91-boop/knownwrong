import pandas as pd

sales = pd.DataFrame({"region": ["east", "east", "west"], "revenue": [120.0, 95.0, 210.0], "cost": [80.0, 60.0, 140.0]})
first_rev = sales.groupby("region")[["revenue"]].nth(0, dropna="any")
print(first_rev)
