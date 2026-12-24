import pandas as pd
from pandas.tseries.offsets import MonthBegin

print(MonthBegin(normalize=True).rollback(pd.Timestamp("2020-04-01 12:34:00")).isoformat())
