import pandas as pd
from pandas.tseries.offsets import BusinessHour

deadline = pd.Timestamp("2026-03-16 11:00")
remind_at = deadline - BusinessHour(2)
print(remind_at)
