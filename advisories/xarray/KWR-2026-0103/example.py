import xarray as xr

ds1 = xr.Dataset({"a": ("x", [1, 2])}, coords={"x": [0, 1], "sensor": "A"})
ds2 = xr.Dataset({"b": ("x", [3, 4])}, coords={"x": [0, 1], "sensor": "B"})
merged = xr.merge([ds1, ds2], compat="minimal")
print("sensor" in merged.coords, len(merged.data_vars))
