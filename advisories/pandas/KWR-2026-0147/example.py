import pandas as pd

events = pd.DataFrame(
    {"logged_at": [pd.NaT, "2024-04-16 09:20:00.123456789"]},
    dtype="datetime64[ns]",
)
latest = events.max(axis=1)
print(latest.iloc[1])
