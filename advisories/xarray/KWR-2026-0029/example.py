import cftime
import xarray as xr

dates = xr.DataArray(
    [cftime.DatetimeNoLeap(1000, 1, 1), cftime.DatetimeNoLeap(1600, 1, 1)],
    dims=["time"],
)
print(dates.mean().values.item())
