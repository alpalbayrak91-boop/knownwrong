import pandas as pd

dates = pd.date_range("2016-08-28", periods=5, freq="21h")
temps = pd.Series([0.0, 9.0, 9.0, 3.0, 9.0], index=dates)
print(temps.resample("15h").interpolate(method="time"))
