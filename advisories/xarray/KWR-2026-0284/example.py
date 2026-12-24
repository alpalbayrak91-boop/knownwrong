import xarray as xr

da = xr.DataArray([0.0, 1.0, 2.0, 3.0, 4.0], dims="time")
print(da.rolling(time=3).argmax().values.tolist())
