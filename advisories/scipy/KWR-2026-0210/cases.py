"""scipy.optimize.least_squares and curve_fit can stop at the initial guess or
stall early with loss='soft_l1' due to catastrophic cancellation in 2*(sqrt(1+z) - 1)."""


def cases():
    return [
        ("trf, soft_l1, z=9e-18", True,
         {"fn": "least_squares", "x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("dogbox, soft_l1, z=9e-18", True,
         {"fn": "least_squares", "x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "dogbox", "dtype": "float64", "scale": 1.0}),
        ("trf, soft_l1, multi-step stall from z=8e-16", True,
         {"fn": "least_squares", "x0": 0.0, "target": 5.0, "f_scale": 1.76776695e8,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("curve_fit, trf, soft_l1 returns initial guess", True,
         {"fn": "curve_fit", "x0": 0.0, "target": 2.5, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("trf, soft_l1, float32 residual, f_scale=1", True,
         {"fn": "least_squares", "x0": 0.0, "target": 1.0, "f_scale": 1.0,
          "loss": "soft_l1", "method": "trf", "dtype": "float32", "scale": 2e-4}),
        ("trf, soft_l1, z=9e-12", False,
         {"fn": "least_squares", "x0": 0.0, "target": 3.0, "f_scale": 1e6,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("curve_fit, trf, soft_l1, normal f_scale", False,
         {"fn": "curve_fit", "x0": 0.0, "target": 2.5, "f_scale": 1e4,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("trf, cauchy, z=9e-18", False,
         {"fn": "least_squares", "x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "cauchy", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("trf, huber, z=9e-18", False,
         {"fn": "least_squares", "x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "huber", "method": "trf", "dtype": "float64", "scale": 1.0}),
    ]


def observed(p):
    import numpy as np
    from scipy.optimize import least_squares, curve_fit

    dt = getattr(np, p.get("dtype", "float64"))
    scale = p.get("scale", 1.0)
    if p.get("fn", "least_squares") == "curve_fit":
        xdata = np.array([1.0, 2.0, 3.0], dtype=np.float64)
        ydata = scale * p["target"] * xdata
        popt, _ = curve_fit(
            lambda x, a: (scale * a * x).astype(dt),
            xdata,
            ydata,
            p0=[p["x0"]],
            method=p["method"],
            loss=p["loss"],
            f_scale=p["f_scale"],
        )
        return float(popt[0])
    kw = {"diff_step": 3.5e-4, "gtol": 1e-12} if p.get("dtype") == "float32" else {"gtol": 1e-12}
    res = least_squares(
        lambda x: (scale * (x - p["target"])).astype(dt),
        [p["x0"]],
        loss=p["loss"],
        f_scale=p["f_scale"],
        method=p["method"],
        **kw,
    )
    return float(res.x[0])


def expected(p):
    return float(p["target"])


def same(a, b):
    # Iterative least_squares with finite-difference Jacobian terminates within
    # its default tolerances (especially for dogbox and float32 residuals);
    # the defect leaves x at x0 or stalled far from target, so 1e-3 cleanly separates them.
    return abs(a - b) <= 1e-3 * max(1.0, abs(b))
