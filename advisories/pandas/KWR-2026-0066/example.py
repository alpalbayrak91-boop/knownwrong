import pandas as pd

sensor = pd.Series([5.0, 5.0, 5.0, 5.0, 5.0])
print(sensor.kurt(), sensor.skew())
