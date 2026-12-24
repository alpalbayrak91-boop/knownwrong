import numpy as np
import xarray as xr

da = xr.DataArray([np.nan, 2.0, np.nan, 3.0], dims="x", coords={"g": ("x", [1, 2, 1, 2])})
print(da.groupby("g").sum().values.tolist())
