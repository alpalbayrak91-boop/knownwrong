import pandas as pd

df = pd.DataFrame({"year": [2024.0], "month": [1.0], "day": [7.0]}).astype("float32")
print(pd.to_datetime(df).iloc[0].isoformat())
