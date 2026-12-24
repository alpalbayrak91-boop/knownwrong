import pandas as pd

df = pd.DataFrame({
    "tier": pd.Categorical(["silver", "gold", "platinum"], categories=["bronze", "silver", "gold", "platinum"]),
    "year": [2025, 2025, 2025],
    "sales": [200, 300, 400],
})
totals = df.groupby(["tier", "year"], observed=True)["sales"].sum()
print(totals.loc[["silver", "gold"]])
