import numpy as np
import xarray as xr

times = xr.DataArray(
    np.array(["1700-01-01", "2200-01-01"], dtype="datetime64[ns]"),
    dims=["time"],
)
print(str(times.mean().values))
