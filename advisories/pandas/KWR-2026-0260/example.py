import pandas as pd

old_prices = pd.DataFrame({"item": ["A", "B", "C"], "qty": [4, 4, 4]})
new_prices = pd.DataFrame({"item": ["A", "B", "C"], "qty": pd.Series([1, 2, 3], dtype="Int64")})
print(old_prices.compare(new_prices))
