import pyarrow as pa
import pandas as pd

ts = pd.to_datetime(["2022-05-01", "2022-05-02", "2023-08-01"], utc=True)
orders = pd.DataFrame({"store": ["A", "A", "B"], "dt": ts.astype(pd.ArrowDtype(pa.timestamp("ns", tz="UTC")))})
print(orders.groupby("store")["dt"].agg(lambda x: x.iloc[0].year).tolist())
