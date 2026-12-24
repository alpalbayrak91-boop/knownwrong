import pandas as pd

event = pd.Timestamp("2023-01-01 00:00:00")
print(event.isoformat(timespec="nanoseconds"))
