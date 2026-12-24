import pandas as pd

events = pd.DataFrame({
    "user": ["a", "b", "a", "b", "a", "b"],
    "ts": pd.date_range("2024-01-01", periods=6, freq="9h"),
})
gb = events.groupby([pd.Grouper(key="ts", freq="D"), "user"])
print(len(gb.groups), gb.groups)
