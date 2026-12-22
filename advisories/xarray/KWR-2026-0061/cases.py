"""xarray: transposed CoordinateTransformIndex coordinate keeps its pre-transpose shape."""


def cases():
    return [
        ("transpose i,k,j", True, {"order": ("i", "k", "j"), "sizes": {"k": 2, "j": 3, "i": 4}}),
        ("transpose j,i,k", True, {"order": ("j", "i", "k"), "sizes": {"k": 2, "j": 3, "i": 4}}),
        ("transpose i,j,k", True, {"order": ("i", "j", "k"), "sizes": {"k": 5, "j": 2, "i": 4}}),
        ("no transpose", False, {"order": ("k", "j", "i"), "sizes": {"k": 2, "j": 3, "i": 4}}),
        ("equal sizes, transpose", False, {"order": ("i", "k", "j"), "sizes": {"k": 3, "j": 3, "i": 3}}),
        ("transpose back to original order", False, {"order": ("k", "j", "i"), "sizes": {"k": 5, "j": 2, "i": 4}}),
    ]


def _make(sizes):
    import numpy as np
    import xarray as xr
    from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

    class Identity(CoordinateTransform):
        def __init__(self):
            super().__init__(coord_names=("z", "y", "x"), dim_size=dict(sizes))

        def forward(self, dim_positions):
            return {name: dim_positions[dim] for name, dim in zip(self.coord_names, self.dims)}

        def reverse(self, coord_labels):
            return {dim: coord_labels[name] for name, dim in zip(self.dims, self.coord_names)}

        def equals(self, other, *, exclude=None):
            return isinstance(other, Identity)

    transform = Identity()
    shape = tuple(sizes[d] for d in transform.dims)
    data = xr.DataArray(
        np.zeros(shape),
        dims=transform.dims,
        coords=xr.Coordinates.from_xindex(CoordinateTransformIndex(transform)),
    )
    return data


def observed(p):
    data = _make(p["sizes"])
    transposed = data.transpose(*p["order"])
    coord = transposed.coords["z"]
    return [list(coord.dims), list(coord.shape)]


def expected(p):
    # A coordinate variable's shape must match the sizes of its own dims in the
    # transposed array: shape == tuple(array.sizes[d] for d in coord.dims).
    # The transform's coord_names are ("z", "y", "x") and its dims are
    # ("k", "j", "i"), so coord "z" is carried by dim "k" and after transpose
    # its dims follow the requested order.
    dims = list(p["order"])
    return [dims, [p["sizes"][d] for d in dims]]
