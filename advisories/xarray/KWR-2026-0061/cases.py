"""xarray: transposed CoordinateTransformIndex coordinate keeps pre-transpose shape."""


def cases():
    return [
        ("da.transpose 3D unequal", True, {
            "api": "da.transpose", "orig_dims": ["k", "j", "i"],
            "order": ["i", "k", "j"], "sizes": {"k": 2, "j": 3, "i": 4},
        }),
        ("ds.transpose 3D unequal", True, {
            "api": "ds.transpose", "orig_dims": ["k", "j", "i"],
            "order": ["j", "i", "k"], "sizes": {"k": 2, "j": 3, "i": 4},
        }),
        ("da.T 2D unequal", True, {
            "api": "da.T", "orig_dims": ["y", "x"],
            "order": ["x", "y"], "sizes": {"y": 2, "x": 5},
        }),
        ("da.transpose 3D partially equal, shape changes", True, {
            "api": "da.transpose", "orig_dims": ["k", "j", "i"],
            "order": ["j", "k", "i"], "sizes": {"k": 2, "j": 3, "i": 2},
        }),
        ("da.transpose same order", False, {
            "api": "da.transpose", "orig_dims": ["k", "j", "i"],
            "order": ["k", "j", "i"], "sizes": {"k": 2, "j": 3, "i": 4},
        }),
        ("da.transpose 3D swap equal-sized dims only", False, {
            "api": "da.transpose", "orig_dims": ["k", "j", "i"],
            "order": ["i", "j", "k"], "sizes": {"k": 2, "j": 3, "i": 2},
        }),
        ("ds.transpose 2D equal sizes", False, {
            "api": "ds.transpose", "orig_dims": ["y", "x"],
            "order": ["x", "y"], "sizes": {"y": 3, "x": 3},
        }),
    ]


def _make(orig_dims, sizes):
    import numpy as np
    import xarray as xr
    from xarray.indexes import CoordinateTransform, CoordinateTransformIndex

    coord_names = tuple("c%d" % i for i in range(len(orig_dims)))

    class Identity(CoordinateTransform):
        def __init__(self):
            super().__init__(
                coord_names=coord_names,
                dim_size=dict((d, sizes[d]) for d in orig_dims),
            )

        def forward(self, dim_positions):
            return dict(
                (name, dim_positions[dim])
                for name, dim in zip(self.coord_names, self.dims)
            )

        def reverse(self, coord_labels):
            return dict(
                (dim, coord_labels[name])
                for dim, name in zip(self.dims, self.coord_names)
            )

        def equals(self, other, *, exclude=None):
            return isinstance(other, Identity)

    transform = Identity()
    shape = tuple(sizes[d] for d in transform.dims)
    return xr.DataArray(
        np.zeros(shape),
        dims=transform.dims,
        coords=xr.Coordinates.from_xindex(CoordinateTransformIndex(transform)),
    )


def observed(p):
    import xarray as xr

    api = p.get("api", "da.transpose")
    data = _make(p["orig_dims"], p["sizes"])
    if api == "da.T":
        out = data.T
    elif api == "ds.transpose":
        out = xr.Dataset({"v": data}).transpose(*p["order"])
    else:
        out = data.transpose(*p["order"])
    coord = out.coords["c0"]
    return [list(coord.dims), list(coord.shape)]


def expected(p):
    dims = list(p["orig_dims"][::-1]) if p.get("api") == "da.T" else list(p["order"])
    return [dims, [p["sizes"][d] for d in dims]]
