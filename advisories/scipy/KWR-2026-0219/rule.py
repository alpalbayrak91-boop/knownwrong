import math
import random


def sample(rng: random.Random):
    method = rng.choice(["LSODA", "LSODA", "RK45", "DOP853", "Radau", "BDF"])
    ode = rng.choice(["exp", "osc", "damped_trig", "const"])
    api = rng.choice(["solve_ivp_sol", "solve_ivp_teval", "direct_left", "direct_right", "solve_ivp_knots"])
    rate = rng.choice([0.05, 0.5, 1.2, 2.5, -0.5])
    rtol = rng.choice([1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-9])
    atol = rtol * 1e-3
    single_step = rng.random() < 0.12
    span = 1e-4 if single_step else round(rng.uniform(1.5, 4.0), 2)
    forward = rng.choice([True, False])
    t0, tf = (0.0, span) if forward else (span, 0.0)
    return {
        "api": api,
        "ode": ode,
        "rate": rate,
        "t0": t0,
        "tf": tf,
        "method": method,
        "rtol": rtol,
        "atol": atol,
        "single_step": single_step,
    }


def applies(p):
    if p["method"] != "LSODA":
        return False
    if p["api"] in ("direct_right", "solve_ivp_knots"):
        return False
    if p["ode"] == "const" or p["t0"] == p["tf"]:
        return False
    if p["single_step"] and (abs(p["rate"] * (p["tf"] - p["t0"])) ** 2) <= p["rtol"]:
        return False
    return True


def workaround(p):
    import numpy as np
    from scipy import integrate

    kind, rate = p["ode"], p["rate"]
    if kind == "exp":
        fun, y0 = (lambda t, y: [-rate * y[0]]), [1.0]
    elif kind == "osc":
        fun, y0 = (lambda t, y: [rate * y[1], -rate * y[0]]), [1.0, 0.0]
    elif kind == "damped_trig":
        fun, y0 = (lambda t, y: [math.cos(rate * t) - 0.4 * y[0]]), [1.0]
    else:
        fun, y0 = (lambda t, y: [rate]), [1.0]

    t0, tf = p["t0"], p["tf"]
    kw = {"rtol": p["rtol"], "atol": p["atol"]}
    if p.get("single_step"):
        kw["first_step"] = abs(tf - t0)
        kw["max_step"] = abs(tf - t0)

    alt = "RK45"
    api = p["api"]
    if api == "solve_ivp_sol":
        sol = integrate.solve_ivp(fun, (t0, tf), y0, method=alt, dense_output=True, **kw)
        probes = np.nextafter(sol.t[:-1], sol.t[-1])
        return float(np.max(np.abs(sol.sol(probes) - sol.y[:, :-1])))
    if api == "solve_ivp_teval":
        raw = integrate.solve_ivp(fun, (t0, tf), y0, method=alt, dense_output=False, **kw)
        probes = np.nextafter(raw.t[:-1], raw.t[-1])
        interp = integrate.solve_ivp(fun, (t0, tf), y0, method=alt, t_eval=probes.tolist(), **kw)
        return float(np.max(np.abs(interp.y - raw.y[:, :-1])))

    solver = integrate.RK45(fun, t0, y0, tf, **kw)
    worst = 0.0
    while solver.status == "running":
        t_left = solver.t
        y_left = solver.y.copy()
        solver.step()
        poly = solver.dense_output()
        worst = max(worst, float(np.max(np.abs(poly(t_left) - y_left))))
    return worst
