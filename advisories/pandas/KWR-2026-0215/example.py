import pandas as pd

events = pd.Series([
    "2000-01-01 00:00:00.012345678",
    "2000-01-31 00:00:00.012345678",
], dtype="datetime64[ns]")
shifted = events + pd.DateOffset(milliseconds=4)
print(shifted)
