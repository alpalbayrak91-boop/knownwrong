"""scipy.optimize.least_squares can stop at the initial guess with loss='soft_l1'.

The old loss formula is rho(z) = 2*(sqrt(1+z) - 1), where
z = (residual / f_scale)**2.  For sufficiently small z, 1+z rounds to 1 in
the residual dtype and rho(z) is computed as exactly zero even though its
derivative is nonzero.  The optimizer can then terminate successfully without moving.
"""


def cases():
    return [
        ("trf, soft_l1, z=9e-18", True,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("dogbox, soft_l1, z=9e-18", True,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "dogbox", "dtype": "float64", "scale": 1.0}),
        ("trf, soft_l1, negative target", True,
         {"x0": 0.0, "target": -2.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("trf, soft_l1, float32 residual, f_scale=1", True,
         {"x0": 0.0, "target": 1.0, "f_scale": 1.0,
          "loss": "soft_l1", "method": "trf", "dtype": "float32", "scale": 2e-4}),
        ("trf, soft_l1, z=9e-12", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e6,
          "loss": "soft_l1", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("dogbox, soft_l1, z=9e-12", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e6,
          "loss": "soft_l1", "method": "dogbox", "dtype": "float64", "scale": 1.0}),
        ("trf, cauchy, z=9e-18", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "cauchy", "method": "trf", "dtype": "float64", "scale": 1.0}),
        ("trf, huber, z=9e-18", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "huber", "method": "trf", "dtype": "float64", "scale": 1.0}),
    ]


def observed(p):
    import numpy as np
    from scipy.optimize import least_squares

    dt = getattr(np, p.get("dtype", "float64"))
    scale = p.get("scale", 1.0)
    res = least_squares(
        lambda x: (scale * (x - p["target"])).astype(dt),
        [p["x0"]],
        loss=p["loss"],
        f_scale=p["f_scale"],
        method=p["method"],
    )
    return float(res.x[0])


def expected(p):
    return float(p["target"])


def same(a, b):
    # Iterative least_squares with finite-difference Jacobian terminates within
    # its default tolerances (especially for dogbox and float32 residuals);
    # the defect leaves x at x0 (error >= 1.0), so 1e-3 cleanly separates them.
    return abs(a - b) <= 1e-3 * max(1.0, abs(b))
