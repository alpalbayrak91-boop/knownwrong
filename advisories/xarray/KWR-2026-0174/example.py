import numpy as np
import pandas as pd
import xarray as xr

src = pd.date_range("2024-01-01", periods=5, freq="6h").as_unit("us")
tgt = pd.DatetimeIndex(["2024-01-01 03:00", "2024-01-01 09:00"]).as_unit("ns")
da = xr.DataArray(np.arange(5.0), coords={"time": src}, dims="time")
print(da.interp(time=tgt).values.tolist())
