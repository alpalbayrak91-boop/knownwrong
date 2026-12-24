import pandas as pd

readings = pd.Series([1.0e-8, 2.0e-8, 1.5e-8, 3.0e-8, 2.5e-8, 1.2e-8, 2.8e-8])
print("skew:", readings.rolling(5).skew().tolist())
print("kurt:", readings.rolling(5).kurt().tolist())
