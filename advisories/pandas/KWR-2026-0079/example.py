import datetime
import pandas as pd

idx = pd.DatetimeIndex(["2020-04-20", "2020-04-21", "2020-04-22"])
targets = [pd.Timestamp("2020-04-20"), datetime.date(2020, 4, 21)]
print(idx.get_indexer(targets).tolist())
