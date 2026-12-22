"""scipy.ndimage.zoom with zoom=1 should be the identity but adds numerical noise."""


def cases():
    cubic = {"zoom": 1, "order": 3, "dtype": "float64"}
    return [
        ("2d float64, non-dyadic values", True,
         dict(cubic, data=[[0.1, 0.2, 0.3], [0.7, 0.9, 1.1]])),
        ("1d float64, thirds", True,
         dict(cubic, data=[1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0])),
        ("3d float64, sequence of ones", True,
         dict(cubic, data=[[[0.1, 0.3], [0.5, 0.7]],
                           [[0.2, 0.4], [0.6, 0.8]]], zoom=[1, 1, 1])),
        ("1d float64, integer-valued data", True,
         dict(cubic, data=[1.0, 2.0, 3.0, 4.0])),
        ("same 2d data but order 0", False,
         dict(cubic, data=[[0.1, 0.2, 0.3], [0.7, 0.9, 1.1]], order=0)),
        ("same 1d data but order 1", False,
         dict(cubic, data=[1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0], order=1)),
        ("same integer-valued data but float32 output", False,
         dict(cubic, data=[1.0, 2.0, 3.0, 4.0], dtype="float32")),
    ]


def observed(p):
    import numpy as np
    from scipy.ndimage import zoom
    data = np.asarray(p["data"], dtype=getattr(np, p["dtype"]))
    return zoom(data, p["zoom"], order=p["order"], prefilter=True).tolist()


def expected(p):
    # The documentation says: "The array is zoomed using spline interpolation
    # of the requested order." A factor of one gives output coordinates
    # 0, 1, ..., n-1, exactly the input sample locations, so interpolation
    # returns the original samples. Orders 0 and 1 also select those samples
    # exactly; the float32 near miss stores these integer-valued samples exactly.
    return p["data"]


def same(a, b):
    # Exact identity is the property under test, so do not hide ulp-sized
    # changes with the default relative tolerance.
    return a == b
