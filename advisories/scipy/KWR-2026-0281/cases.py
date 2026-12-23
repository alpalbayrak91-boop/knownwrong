"""Balanced descriptor Riccati solves can return matrices with large residuals."""


def cases():
    base = {
        "a": [[3.0, -3.0], [-1.0, -1.0]],
        "b": [[3.0], [-2.0]],
        "q": [[1.0, 0.0], [0.0, 1.0]],
        "r": [[1.0]],
        "e": [[1.0, -2.0], [0.0, 100.0]],
    }
    return [
        ("CARE with descriptor and balancing", True,
         dict(base, solver="care", balanced=True)),
        ("DARE with descriptor and balancing", True,
         dict(base, solver="dare", balanced=True)),
        # Doubling B and quadrupling R leaves B R^-1 B^T, and hence this CARE,
        # exactly unchanged; it is another valid public-API formulation.
        ("CARE with equivalently scaled B and R", True,
         dict(base, solver="care", balanced=True,
              b=[[6.0], [-4.0]], r=[[4.0]])),
        ("CARE near miss: balancing disabled", False,
         dict(base, solver="care", balanced=False)),
        ("DARE near miss: balancing disabled", False,
         dict(base, solver="dare", balanced=False)),
        ("CARE near miss: no descriptor matrix", False,
         dict(base, solver="care", balanced=True, e=None)),
    ]


def observed(p):
    import numpy as np
    from scipy.linalg import solve_continuous_are, solve_discrete_are

    a = np.asarray(p["a"], dtype=float)
    b = np.asarray(p["b"], dtype=float)
    q = np.asarray(p["q"], dtype=float)
    r = np.asarray(p["r"], dtype=float)
    e = None if p["e"] is None else np.asarray(p["e"], dtype=float)

    if p["solver"] == "care":
        x = solve_continuous_are(a, b, q, r, e=e, balanced=p["balanced"])
    else:
        x = solve_discrete_are(a, b, q, r, e=e, balanced=p["balanced"])

    # With e=None the defining equations use E=I.
    ee = np.eye(a.shape[0]) if e is None else e
    if p["solver"] == "care":
        g = ee.T @ x @ b
        residual = (a.T @ x @ ee + ee.T @ x @ a
                    - g @ np.linalg.solve(r, g.T) + q)
    else:
        g = a.T @ x @ b
        residual = (a.T @ x @ a - ee.T @ x @ ee
                    - g @ np.linalg.solve(r + b.T @ x @ b, g.T) + q)
    return float(np.abs(residual).max())


def expected(p):
    # observed() is the maximum absolute entry of the documented defining equation:
    # CARE: A^T X E + E^T X A - E^T X B R^-1 B^T X E + Q = 0.
    # DARE: A^T X A - E^T X E
    #       - A^T X B (R + B^T X B)^-1 B^T X A + Q = 0.
    # Thus the correct residual is exactly zero for every payload; this is a
    # mathematical fact, not a table of precomputed Riccati solutions.
    return 0.0


def same(a, b):
    # Correct floating-point solutions need only make the residual roundoff-sized.
    return abs(a - b) <= 1e-8
