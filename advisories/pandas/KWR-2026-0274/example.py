import pandas as pd

prices = pd.Series(["10", "20", "30"], dtype="object")
print(prices.mean())
