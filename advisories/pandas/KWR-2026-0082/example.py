import pandas as pd

df = pd.DataFrame({
    "acct": [1, 1],
    "event_id": pd.array([2**53 + 1, 2**53 + 3], dtype="Int64"),
})
print(df.groupby("acct")["event_id"].min())
