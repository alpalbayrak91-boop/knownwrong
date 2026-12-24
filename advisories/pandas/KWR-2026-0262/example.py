import pandas as pd

events = pd.DataFrame({
    "scheduled": pd.to_datetime(["2022-10-15 11:00", "2022-10-15 12:00", "2022-10-15 13:00"]),
    "room": [101, 102, 103],
})
events.loc[[1, 2], ["scheduled"]] = events["scheduled"] + pd.Timedelta(days=1)
print(events)
