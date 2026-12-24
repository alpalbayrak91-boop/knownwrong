import pandas as pd

prices = pd.Series([42.0, 42.0, 42.0, 42.0, 42.0, 42.0])
print("skew:", prices.rolling(5).skew().tolist())
print("kurt:", prices.rolling(5).kurt().tolist())
