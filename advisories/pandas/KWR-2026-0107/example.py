import pandas as pd

sales = pd.DataFrame({
    "region": pd.Categorical(["north", "south", None, "north"]),
    "amount": [100.0, 200.0, 50.0, 150.0],
})
print(sales.groupby("region", dropna=False)["amount"].sum().to_dict())
