import numpy as np
import xarray as xr
from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

class Grid(CoordinateTransform):
    def __init__(self):
        super().__init__(coord_names=("y", "x"), dim_size={"row": 2, "col": 5})
    def forward(self, pos):
        return {"y": pos["row"], "x": pos["col"]}

da = xr.DataArray(np.zeros((2, 5)), dims=("row", "col"), coords=xr.Coordinates.from_xindex(CoordinateTransformIndex(Grid())))
print(da.transpose("col", "row").coords["y"].shape)
