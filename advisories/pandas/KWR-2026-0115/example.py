import pandas as pd

start = pd.Period("2024-01-01 09:00", freq="30min")
slots = pd.period_range(start=start, periods=4)
print([str(p) for p in slots])
