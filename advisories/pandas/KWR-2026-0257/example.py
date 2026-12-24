import pandas as pd

settlement_dates = pd.DatetimeIndex(["2024-01-15", "2024-02-15"]).as_unit("s")
offset = pd.offsets.CustomBusinessMonthEnd(offset=pd.Timedelta(microseconds=500))
print(settlement_dates + offset)
