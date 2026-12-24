import pandas as pd

sales = pd.DataFrame({
    "day": ["Mon", "Mon", "Tue", "Tue", "Tue"],
    "sector": pd.Categorical(["Tech", "Energy", "Tech", "Energy", None], categories=["Tech", "Energy"]),
    "amount": [10.0, 5.0, 12.0, 20.0, 8.0],
})
print(sales.groupby(["day", "sector"], observed=False)["amount"].sum())
