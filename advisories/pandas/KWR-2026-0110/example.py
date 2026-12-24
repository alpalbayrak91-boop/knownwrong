import pandas as pd

days = pd.date_range("2021-10-18", periods=9, freq="B").to_period()
every_other = days[::2].to_timestamp()
print(every_other)
