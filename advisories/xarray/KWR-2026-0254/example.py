import xarray as xr

temps = xr.DataArray([10.0, 20.0, 30.0], coords={"x": [0.5, 1.5, 2.5]}, dims=["x"])
means = temps.groupby_bins("x", [0, 1, 2, 3], labels=["low", "mid", "high"]).mean()
print(float(means.sel(x_bins="high").item()))
