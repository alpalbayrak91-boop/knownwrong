import pandas as pd
import xarray as xr

idx = pd.MultiIndex.from_tuples(
    [(1, 1), (1, 0), (0, 1), (0, 0)], names=["row", "col"]
)
s = pd.Series([8.0, 4.0, 2.0, 1.0], index=idx)
da = xr.DataArray.from_series(s, sparse=True)
print([float(da.isel(row=i).sum().values) for i in range(2)])
