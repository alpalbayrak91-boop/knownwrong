import pandas as pd

sensors = pd.DataFrame({"t0": [1.0, 4.0], "t1": [2.0, 5.0], "t2": [3.0, 6.0]}, dtype="float32")
print(sensors.ewm(alpha=0.5, axis=1).mean())
