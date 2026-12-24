import pandas as pd
import xarray as xr

idx = pd.MultiIndex(
    levels=[["west", "east"], ["2020"]],
    codes=[[0, 1], [0, 0]],
    names=["region", "year"],
)
df = pd.DataFrame({"sales": [120, 340]}, index=idx)
ds = xr.Dataset.from_dataframe(df)
print(int(ds["sales"].sel(region="east", year="2020").item()))
