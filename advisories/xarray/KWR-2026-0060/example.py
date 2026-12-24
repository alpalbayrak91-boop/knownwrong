import xarray as xr

x = xr.DataArray([1j, 2j, 3j, 4j])
print(xr.corr(x, x).item())
