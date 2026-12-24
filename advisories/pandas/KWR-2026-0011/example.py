import pandas as pd

s = pd.Series([1.2e3, 1.3e17, 1.5e17, 1.995e3, 1.990e3])
print("std:", s.rolling(2).std().tolist())
print("var:", s.rolling(2).var().tolist())
