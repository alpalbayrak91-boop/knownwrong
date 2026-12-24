import pandas as pd

df = pd.DataFrame({
    "route": ["A", "A", "A"],
    "elapsed": pd.to_timedelta(["1 days", "3 days", pd.NaT]),
})
print(df.groupby("route")["elapsed"].mean())
