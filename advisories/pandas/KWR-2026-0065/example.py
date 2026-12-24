import pandas as pd

shipments = pd.DataFrame({
    "ordered": pd.to_datetime([pd.NaT, "2020-01-01"], utc=True),
    "delivered": pd.to_datetime(["2020-01-02", "2020-01-03"], utc=True),
})
earliest = shipments.min(axis=1, skipna=False)
print(earliest.tolist())
