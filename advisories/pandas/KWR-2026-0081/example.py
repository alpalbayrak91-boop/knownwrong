import pandas as pd

sales = pd.Series([None, 10.0, 20.0, 30.0])
window = sales.rolling(window=2)
_ = window.count()
print(window.sum().tolist())
