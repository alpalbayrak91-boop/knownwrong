"""Condition and workaround for KWR-2026-0189."""
from fractions import Fraction


def _to_float(val):
    return float(Fraction(str(val)))


def sample(rng):
    branch = rng.choice([
        "steep_vertical",
        "steep_vertical",
        "shallow_horizontal",
        "shallow_horizontal",
        "steep_int",
        "vertical",
        "horizontal",
        "circle",
        "oblique",
    ])
    h_int = rng.choice([3, 4, 5, 6])
    v_int = rng.choice([2, 3, 4, 5])
    if branch == "circle":
        v_int = h_int
    elif h_int == v_int:
        v_int = h_int + 1

    if branch == "steep_int":
        h, v = h_int, v_int
    else:
        mode = rng.choice(["both", "h_only", "v_only"])
        h = float(h_int) if mode in ("both", "h_only") else h_int
        v = float(v_int) if mode in ("both", "v_only") else v_int

    cx, cy = (0, 0) if rng.random() < 0.7 else (rng.choice([-5, 3, 10]), rng.choice([-4, 2, 20]))

    if branch == "vertical":
        ax = cx + rng.choice([-0.002, -0.001, 0.001, 0.002])
        bx = ax
        ay = cy + rng.choice([-1, 1]) * 0.5 * v_int
        by = cy + rng.choice([-1, 1]) * 0.85 * v_int
    elif branch == "horizontal":
        ay = cy + rng.choice([-0.002, -0.001, 0.001, 0.002])
        by = ay
        ax = cx + rng.choice([-1, 1]) * 0.5 * h_int
        bx = cx + rng.choice([-1, 1]) * 0.85 * h_int
    elif branch == "oblique":
        ax = cx + round(rng.uniform(-0.8, 0.8), 2)
        ay = cy + round(rng.uniform(-0.8, 0.8), 2)
        bx = round(ax + rng.choice([-0.6, -0.4, 0.4, 0.6]), 2)
        by = round(ay + rng.choice([-0.7, -0.5, 0.5, 0.7]), 2)
    elif branch == "shallow_horizontal":
        sign_x = rng.choice([-1, 1])
        ax = cx + sign_x * 0.5 * h_int
        bx = cx + sign_x * 0.85 * h_int
        sgn = rng.choice([-1, 1])
        if rng.random() < 0.75:
            yc_target = sgn * v_int * rng.uniform(1.2e-4, 2.2e-4)
            dy = -sgn * rng.choice([0.0002, 0.0003, 0.0004, 0.0005])
        else:
            yc_target = sgn * v_int * rng.uniform(1.0e-3, 3.0e-3)
            dy = -sgn * rng.choice([0.0002, 0.0004, 0.0006])
        ay = cy + round(yc_target - dy * (0.5 / 0.35), 6)
        by = round(ay + dy, 6)
    else:
        sign_y = rng.choice([-1, 1])
        ay = cy + sign_y * 0.5 * v_int
        by = cy + sign_y * 0.85 * v_int
        sgn = rng.choice([-1, 1])
        if rng.random() < 0.75:
            xc_target = sgn * h_int * rng.uniform(1.2e-4, 2.2e-4)
            dx = -sgn * rng.choice([0.0002, 0.0003, 0.0004, 0.0005])
        else:
            xc_target = sgn * h_int * rng.uniform(1.0e-3, 3.0e-3)
            dx = -sgn * rng.choice([0.0002, 0.0004, 0.0006])
        ax = cx + round(xc_target - dx * (0.5 / 0.35), 6)
        bx = round(ax + dx, 6)

    p = {"A": (ax, ay), "B": (bx, by), "h": h, "v": v}
    if (cx, cy) != (0, 0):
        p["center"] = (cx, cy)
    return p


def applies(p):
    h_raw, v_raw = p["h"], p["v"]
    if not (isinstance(h_raw, float) or isinstance(v_raw, float)):
        return False
    h, v = _to_float(h_raw), _to_float(v_raw)
    if h == v:
        return False
    cx, cy = (_to_float(val) for val in p.get("center", (0, 0)))
    ax, ay = _to_float(p["A"][0]) - cx, _to_float(p["A"][1]) - cy
    bx, by = _to_float(p["B"][0]) - cx, _to_float(p["B"][1]) - cy
    dx, dy = bx - ax, by - ay
    if dx == 0.0 or dy == 0.0:
        return False

    yv = v if dy > 0 else -v
    tv = (yv - ay) / dy
    if tv > 0:
        xc = ax + tv * dx
        rel_v = 0.5 * (xc / h) ** 2
        if rel_v < 3e-8 and (rel_v * v * abs(dx)) > 1e-12:
            return True

    xh = h if dx > 0 else -h
    th = (xh - ax) / dx
    if th > 0:
        yc = ay + th * dy
        rel_h = 0.5 * (yc / v) ** 2
        if rel_h < 3e-8 and (rel_h * h * abs(dy)) > 1e-12:
            return True

    return False


def workaround(p):
    from sympy import Rational
    from sympy.geometry import Ellipse, Point2D, Ray, intersection

    def exact(val):
        return Rational(str(val))

    cx, cy = (exact(val) for val in p.get("center", (0, 0)))
    ray = Ray(
        Point2D(exact(p["A"][0]), exact(p["A"][1])),
        Point2D(exact(p["B"][0]), exact(p["B"][1])),
    )
    ellipse = Ellipse(center=Point2D(cx, cy), hradius=exact(p["h"]), vradius=exact(p["v"]))
    return len(intersection(ray, ellipse))
