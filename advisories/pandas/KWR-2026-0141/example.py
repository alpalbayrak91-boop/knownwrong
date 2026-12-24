import pandas as pd

shifts = pd.period_range(start="2021-01-01", periods=3, freq="2h")
elapsed = shifts - shifts[0]
print(elapsed)
