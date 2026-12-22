"""scipy.optimize.least_squares can stop at the initial guess with loss='soft_l1'.

The old loss formula is rho(z) = 2*(sqrt(1+z) - 1), where
z = (residual / f_scale)**2.  For sufficiently small z, 1+z rounds to 1 in
float64 and rho(z) is computed as exactly zero even though its derivative is
nonzero.  The optimizer can then terminate successfully without moving.
"""


def cases():
    return [
        # Unit residuals keep the gradient O(1); only f_scale drives z into
        # the cancellation regime.  Here z = (3 / 1e9)**2 = 9e-18.
        ("trf, soft_l1, z=9e-18", True,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf"}),
        ("dogbox, soft_l1, z=9e-18", True,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "dogbox"}),
        # Negative target: z = (-2 / 1e9)**2 = 4e-18.
        ("trf, soft_l1, negative target", True,
         {"x0": 0.0, "target": -2.0, "f_scale": 1e9,
          "loss": "soft_l1", "method": "trf"}),

        # Same residuals and methods, but z = 9e-12 is safely above the
        # rounding threshold, so the old loss formula still permits convergence.
        ("trf, soft_l1, z=9e-12", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e6,
          "loss": "soft_l1", "method": "trf"}),
        ("dogbox, soft_l1, z=9e-12", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e6,
          "loss": "soft_l1", "method": "dogbox"}),
        # Same tiny z but a different loss: cauchy uses log1p and does not
        # share soft_l1's sqrt(1+z)-1 cancellation.
        ("trf, cauchy, z=9e-18", False,
         {"x0": 0.0, "target": 3.0, "f_scale": 1e9,
          "loss": "cauchy", "method": "trf"}),
    ]


def observed(p):
    from scipy.optimize import least_squares
    res = least_squares(
        lambda x: x - p["target"],
        [p["x0"]],
        loss=p["loss"],
        f_scale=p["f_scale"],
        method=p["method"],
    )
    return float(res.x[0])


def expected(p):
    # The single residual x-target vanishes only at x=target.  Both soft_l1
    # and cauchy are strictly increasing functions of the squared scaled
    # residual, so each cost has its unique minimum at that point, regardless
    # of the positive f_scale or the optimization method.
    return float(p["target"])
