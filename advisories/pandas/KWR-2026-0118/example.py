import pandas as pd

# High-precision timestamp offset (> 2**53 ns) scaled by a whole-numbered float.
offset = pd.Timedelta(9007199254740993, unit="ns")
scaled = offset * 1.0
print(scaled.value)
