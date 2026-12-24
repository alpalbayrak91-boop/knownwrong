import pandas as pd

idx = pd.MultiIndex.from_product([["sensor_a", "sensor_b"], [(0, 1), (1, 0)]], names=["sensor", "grid"])
readings = pd.DataFrame({"temp": [21.5, 22.0, 19.8, 20.1]}, index=idx)
print(readings.loc[("sensor_a", (0, 1)), :])
