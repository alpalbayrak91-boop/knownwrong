"""scipy.ndimage.zoom with zoom=1 and prefilter=True should be the identity for
spline orders 2 to 5, but adds spline round-off noise (and integer pixel shifts) on affected releases."""
import struct


def cases():
    cubic = {"zoom": 1, "order": 3, "dtype": "float64", "prefilter": True, "mode": "constant"}
    return [
        ("2d float64, order=3, non-dyadic", True,
         dict(cubic, data=[[0.1, 0.2, 0.3], [0.7, 0.9, 1.1]])),
        ("1d float64, order=2, integers", True,
         dict(cubic, data=[1.0, 2.0, 3.0, 4.0], order=2)),
        ("1d float64, order=5, thirds", True,
         dict(cubic, data=[1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0], order=5)),
        ("2d uint8 image, order=5, grid-mirror shifts pixels", True,
         dict(cubic, data=[[75, 64, 174, 58, 193], [39, 114, 41, 136, 186]],
              dtype="uint8", order=5, mode="grid-mirror")),
        ("2d int16 image, order=3, reflect shifts pixels", True,
         dict(cubic, data=[[750, 640, -1740, 580], [390, -1140, 410, 1360]],
              dtype="int16", order=3, mode="reflect")),
        ("3d float64, sequence of ones", True,
         dict(cubic, data=[[[0.1, 0.3], [0.5, 0.7]],
                           [[0.2, 0.4], [0.6, 0.8]]], zoom=[1, 1, 1])),
        ("2d complex128, order=3", True,
         dict(cubic, data=[[[0.1, 0.3], [0.2, 0.1]], [[0.7, 0.2], [0.9, 0.4]]], dtype="complex128")),
        ("2d float32, order=3, reflect", True,
         dict(cubic, data=[[4.0, 0.3, 2.0], [0.9, 0.6, 0.9]], dtype="float32", mode="reflect")),
        ("same 2d data but order 0", False,
         dict(cubic, data=[[0.1, 0.2, 0.3], [0.7, 0.9, 1.1]], order=0)),
        ("same 1d data but order 1", False,
         dict(cubic, data=[1.0 / 3.0, 2.0 / 3.0, 1.0, 4.0 / 3.0], order=1)),
        ("same 2d data but order 1, reflect", False,
         dict(cubic, data=[[4.0, 0.3, 2.0], [0.9, 0.6, 0.9]], dtype="float32", order=1, mode="reflect")),
    ]


def _to_array(p):
    import numpy as np

    if p["dtype"] in ("complex128", "complex64"):
        base_dt = np.float64 if p["dtype"] == "complex128" else np.float32
        raw = np.asarray(p["data"], dtype=base_dt)
        return (raw[..., 0] + 1j * raw[..., 1]).astype(getattr(np, p["dtype"]))
    return np.asarray(p["data"], dtype=getattr(np, p["dtype"]))


def _to_plain(arr, dtype):
    if dtype in ("complex128", "complex64"):
        import numpy as np
        return np.stack([arr.real, arr.imag], axis=-1).tolist()
    return arr.tolist()


def _round_f32(x):
    if isinstance(x, list):
        return [_round_f32(v) for v in x]
    return struct.unpack("f", struct.pack("f", float(x)))[0]


def observed(p):
    import numpy as np
    from scipy.ndimage import zoom

    data = _to_array(p)
    mode = p.get("mode", "constant")
    prefilter = p.get("prefilter", True)
    out_dt = p.get("output_dtype")
    if out_dt is not None:
        res = zoom(data, p["zoom"], output=getattr(np, out_dt), order=p["order"], mode=mode, prefilter=prefilter)
        return _to_plain(res, out_dt)
    if p.get("use_output", False):
        out = np.empty_like(data)
        zoom(data, p["zoom"], output=out, order=p["order"], mode=mode, prefilter=prefilter)
        return _to_plain(out, p["dtype"])
    res = zoom(data, p["zoom"], order=p["order"], mode=mode, prefilter=prefilter)
    return _to_plain(res, p["dtype"])


def _cast_plain(x, target_dtype):
    if isinstance(x, list):
        return [_cast_plain(v, target_dtype) for v in x]
    if target_dtype in ("float32", "complex64"):
        return _round_f32(x)
    if target_dtype in ("int8", "uint8", "int16", "uint16", "int32", "uint32", "int64", "uint64"):
        return int(x)
    return float(x)


def expected(p):
    target_dt = p.get("output_dtype") or p["dtype"]
    if target_dt in ("float32", "complex64") or p.get("output_dtype"):
        return _cast_plain(p["data"], target_dt)
    return p["data"]


def same(a, b):
    # Exact identity is the property under test, so do not hide ulp-sized changes.
    return a == b
