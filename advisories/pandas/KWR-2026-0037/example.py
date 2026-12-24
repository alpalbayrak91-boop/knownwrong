import pandas as pd

errors = pd.Series([0.0] * 28 + [-1e-7, 1e-7])
print(round(float(errors.kurt()), 4))
