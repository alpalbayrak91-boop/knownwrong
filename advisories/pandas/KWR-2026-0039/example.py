import pandas as pd

prices = pd.Series([10.0, 11.0, 13.0, 17.0])
print(prices.rolling(3).sem())
