"""LSODA dense_output and solve_ivp interpolation fail C0 continuity on order-change steps."""
import math


def cases():
    return [
        ("solve_ivp LSODA dense_output, exponential decay", True,
         {"api": "solve_ivp_sol", "ode": "exp", "rate": 0.9, "t0": 0.0, "tf": 3.0,
          "method": "LSODA", "rtol": 1e-3, "atol": 1e-6, "single_step": False}),
        ("solve_ivp LSODA t_eval near step left endpoints, backward", True,
         {"api": "solve_ivp_teval", "ode": "osc", "rate": 1.2, "t0": 3.5, "tf": 0.0,
          "method": "LSODA", "rtol": 1e-4, "atol": 1e-7, "single_step": False}),
        ("direct LSODA.dense_output() left endpoint, damped cosine", True,
         {"api": "direct_left", "ode": "damped_trig", "rate": 1.1, "t0": 0.0, "tf": 3.0,
          "method": "LSODA", "rtol": 1e-4, "atol": 1e-7, "single_step": False}),
        ("solve_ivp RK45 dense_output near miss", False,
         {"api": "solve_ivp_sol", "ode": "osc", "rate": 1.0, "t0": 0.0, "tf": 3.0,
          "method": "RK45", "rtol": 1e-4, "atol": 1e-7, "single_step": False}),
        ("solve_ivp LSODA constant-derivative ODE (stays order 1) near miss", False,
         {"api": "solve_ivp_sol", "ode": "const", "rate": 1.5, "t0": 0.0, "tf": 3.0,
          "method": "LSODA", "rtol": 1e-4, "atol": 1e-7, "single_step": False}),
        ("solve_ivp LSODA single accepted step (no order change) near miss", False,
         {"api": "solve_ivp_sol", "ode": "exp", "rate": 0.9, "t0": 0.0, "tf": 1e-4,
          "method": "LSODA", "rtol": 1e-3, "atol": 1e-6, "single_step": True}),
        ("direct LSODA.dense_output() right endpoint near miss", False,
         {"api": "direct_right", "ode": "exp", "rate": 0.9, "t0": 0.0, "tf": 3.0,
          "method": "LSODA", "rtol": 1e-3, "atol": 1e-6, "single_step": False}),
    ]


def _make_ode(kind, rate):
    if kind == "exp":
        return (lambda t, y: [-rate * y[0]]), [1.0]
    if kind == "osc":
        return (lambda t, y: [rate * y[1], -rate * y[0]]), [1.0, 0.0]
    if kind == "damped_trig":
        return (lambda t, y: [math.cos(rate * t) - 0.4 * y[0]]), [1.0]
    return (lambda t, y: [rate]), [1.0]


def observed(p):
    import numpy as np
    from scipy import integrate

    fun, y0 = _make_ode(p["ode"], p["rate"])
    t0, tf = p["t0"], p["tf"]
    kw = {"rtol": p["rtol"], "atol": p["atol"]}
    if p.get("single_step"):
        kw["first_step"] = abs(tf - t0)
        kw["max_step"] = abs(tf - t0)

    api = p["api"]
    if api == "solve_ivp_sol":
        sol = integrate.solve_ivp(fun, (t0, tf), y0, method=p["method"], dense_output=True, **kw)
        probes = np.nextafter(sol.t[:-1], sol.t[-1])
        return float(np.max(np.abs(sol.sol(probes) - sol.y[:, :-1])))

    if api == "solve_ivp_teval":
        raw = integrate.solve_ivp(fun, (t0, tf), y0, method=p["method"], dense_output=False, **kw)
        probes = np.nextafter(raw.t[:-1], raw.t[-1])
        interp = integrate.solve_ivp(fun, (t0, tf), y0, method=p["method"], t_eval=probes.tolist(), **kw)
        return float(np.max(np.abs(interp.y - raw.y[:, :-1])))

    if api == "solve_ivp_knots":
        integrate.solve_ivp(fun, (t0, tf), y0, method=p["method"], dense_output=False, **kw)
        return 0.0

    solver_cls = getattr(integrate, p["method"])
    solver = solver_cls(fun, t0, y0, tf, **kw)
    worst = 0.0
    while solver.status == "running":
        t_left = solver.t
        y_left = solver.y.copy()
        solver.step()
        poly = solver.dense_output()
        if api == "direct_left":
            worst = max(worst, float(np.max(np.abs(poly(t_left) - y_left))))
        else:
            worst = max(worst, float(np.max(np.abs(poly(solver.t) - solver.y))))
    return worst


def expected(p):
    return 0.0


def same(a, b):
    # Fixed 1.12.0 continuity error stays <= 1e-10 across all sampled tolerances and rates.
    return abs(a - b) <= 1e-10
