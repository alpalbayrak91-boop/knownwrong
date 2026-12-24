import pandas as pd

df = pd.DataFrame({
    "user": ["u1", "u1", "u1"],
    "seen_at": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02"]),
})
print(df.groupby("user")["seen_at"].transform("nunique"))
