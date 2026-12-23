"""Complex scipy.fft DCT/DST transforms use orthogonalization despite orthogonalize=False."""
import math


def cases():
    x = [1.0, -2.0, 0.5, 3.0]
    return [
        ("DCT-I, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 1, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 2, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-III, complex, ortho, orthogonalize=False", True,
         {"func": "dct", "type": 3, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": False}),
        ("DST-II, complex, ortho, orthogonalize=False", True,
         {"func": "dst", "type": 2, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": False}),
        ("DST-III, complex, ortho, orthogonalize=False", True,
         {"func": "dst", "type": 3, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-I, real dtype near miss", False,
         {"func": "dct", "type": 1, "x": x, "complex": False,
          "norm": "ortho", "orthogonalize": False}),
        ("DST-II, real dtype near miss", False,
         {"func": "dst", "type": 2, "x": x, "complex": False,
          "norm": "ortho", "orthogonalize": False}),
        ("DCT-II, orthogonalize=True near miss", False,
         {"func": "dct", "type": 2, "x": x, "complex": True,
          "norm": "ortho", "orthogonalize": True}),
        ("DST-III, norm=None near miss", False,
         {"func": "dst", "type": 3, "x": x, "complex": True,
          "norm": None, "orthogonalize": False}),
    ]


def observed(p):
    from scipy import fft
    x = [complex(v) for v in p["x"]] if p["complex"] else list(p["x"])
    fn = getattr(fft, p["func"])
    y = fn(x, type=p["type"], norm=p["norm"],
           orthogonalize=p["orthogonalize"])
    return [float(v.real) for v in y]


def expected(p):
    # These are SciPy's documented norm=None definitions. With norm="ortho"
    # and orthogonalize=False, only the common scale is applied:
    # 1/sqrt(2*(N-1)) for DCT-I and 1/sqrt(2*N) for types II/III.
    # The additional endpoint weights for orthogonalize=True are needed only
    # for the near-miss case and follow the documented orthogonal matrix.
    func, t = p["func"], p["type"]
    x = list(p["x"])
    N = len(x)
    root2 = math.sqrt(2.0)
    orthogonal = p["norm"] == "ortho" and p["orthogonalize"]

    if orthogonal:
        if func == "dct" and t == 1:
            x[0] *= root2
            x[-1] *= root2
        elif func == "dct" and t == 3:
            x[0] *= root2
        elif func == "dst" and t == 3:
            x[-1] *= root2

    out = []
    for k in range(N):
        if func == "dct" and t == 1:
            s = x[0] + (-1) ** k * x[-1]
            s += 2 * sum(x[n] * math.cos(math.pi * k * n / (N - 1))
                         for n in range(1, N - 1))
        elif func == "dct" and t == 2:
            s = 2 * sum(x[n] * math.cos(math.pi * k * (2 * n + 1) / (2 * N))
                        for n in range(N))
        elif func == "dct" and t == 3:
            s = x[0] + 2 * sum(
                x[n] * math.cos(math.pi * n * (2 * k + 1) / (2 * N))
                for n in range(1, N))
        elif func == "dst" and t == 2:
            s = 2 * sum(
                x[n] * math.sin(math.pi * (k + 1) * (2 * n + 1) / (2 * N))
                for n in range(N))
        else:  # DST-III
            s = (-1) ** k * x[-1] + 2 * sum(
                x[n] * math.sin(math.pi * (n + 1) * (2 * k + 1) / (2 * N))
                for n in range(N - 1))
        out.append(s)

    if p["norm"] is None:
        return out

    if func == "dct" and t == 1:
        scale = 1.0 / math.sqrt(2 * (N - 1))
    else:
        scale = 1.0 / math.sqrt(2 * N)
    out = [scale * v for v in out]

    if orthogonal:
        if func == "dct" and t == 1:
            out[0] /= root2
            out[-1] /= root2
        elif func == "dct" and t == 2:
            out[0] /= root2
        elif func == "dst" and t == 2:
            out[-1] /= root2
    return out


def same(a, b):
    # Direct trigonometric sums and pocketfft can differ by a few ulps.
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return math.isclose(float(a), float(b), rel_tol=1e-9, abs_tol=1e-11)
