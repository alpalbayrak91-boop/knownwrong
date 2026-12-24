import pandas as pd

dates = pd.date_range("2023-01-01", "2023-01-10", unit="s")
spikes = pd.Series([1, 0, 0, 0, 0, 0, 0, 0, 0, 0], index=dates)
print(spikes.rolling("4D").max())
