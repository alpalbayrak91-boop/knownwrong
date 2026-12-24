import pandas as pd

df = pd.DataFrame({
    "job": ["a", "a", "b"],
    "dur": pd.to_timedelta([pd.NaT, "5s", "4s"]),
})
print(df.groupby("job")["dur"].sum())
