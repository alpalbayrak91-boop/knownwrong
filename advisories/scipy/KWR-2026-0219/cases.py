"""LSODA dense output can fail to reproduce the left endpoint of a step.

The bad steps are those on which LSODA prepares an order increase.  Instead of
inspecting private order counters, check the public interpolation invariant on
every accepted step of y' = -y.  Loose tolerances make the old error much larger
than floating-point roundoff.
"""


def make_payload(t_end=2.0, method="LSODA", endpoint="left"):
    return {
        "t_end": t_end,
        "method": method,
        "endpoint": endpoint,
        "first_step": 0.1,
        "max_step": 0.25,
        "rtol": 1e-3,
        "atol": 1e-6,
    }


def cases():
    return [
        ("LSODA dense output at left endpoints, 2 time units", True,
         make_payload(t_end=2.0)),
        ("LSODA dense output at left endpoints, 3 time units", True,
         make_payload(t_end=3.0)),
        ("LSODA dense output at left endpoints, 4 time units", True,
         make_payload(t_end=4.0)),
        ("LSODA at right endpoints, where its polynomial is anchored", False,
         make_payload(endpoint="right")),
        ("RK45 dense output at left endpoints", False,
         make_payload(method="RK45")),
        ("Radau dense output at left endpoints", False,
         make_payload(method="Radau")),
    ]


def decay(t, y):
    return [-y[0]]


def observed(p):
    from scipy import integrate

    solver_type = getattr(integrate, p["method"])
    solver = solver_type(
        decay, 0.0, [1.0], p["t_end"],
        first_step=p["first_step"], max_step=p["max_step"],
        rtol=p["rtol"], atol=p["atol"],
    )

    worst = 0.0
    while solver.status == "running":
        t_left = solver.t
        y_left = float(solver.y[0])
        solver.step()
        interpolant = solver.dense_output()

        if p["endpoint"] == "left":
            interpolated = float(interpolant(t_left)[0])
            reference = y_left
        else:
            interpolated = float(interpolant(solver.t)[0])
            reference = float(solver.y[0])

        worst = max(worst, abs(interpolated - reference))

    return worst


def expected(p):
    # DenseOutput is documented as a "local interpolant over step made by an
    # ODE solver".  Consequently its values at the two step endpoints are the
    # solver states at those endpoints, so the endpoint discrepancy measured
    # above is zero up to roundoff.  Gh-14480 violates this at the left endpoint.
    return 0.0


def same(a, b):
    # Correct interpolants agree to roundoff; the defective LSODA interpolant
    # has a much larger, tolerance-sized jump on an order-increase step.
    return abs(a - b) <= 1e-8
