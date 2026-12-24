"""Condition and workaround for KWR-2026-0189."""


def sample(rng):
    branch = rng.choice(["steep_float", "steep_float", "steep_int", "vertical", "circle", "oblique"])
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

    sign_y = rng.choice([-1, 1])
    ay = sign_y * 0.5 * v_int
    by = sign_y * 0.85 * v_int

    if branch == "vertical":
        ax = rng.choice([-0.002, -0.001, 0.001, 0.002])
        bx = ax
    elif branch == "oblique":
        ax = round(rng.uniform(-0.8, 0.8), 2)
        dx = rng.choice([-0.6, -0.4, -0.2, 0.2, 0.4, 0.6])
        bx = round(ax + dx, 2)
    else:
        # Pick steep rays either inside the snapping band (rel < 3e-8) or clearly outside (rel > 2e-7).
        sgn = rng.choice([-1, 1])
        if rng.random() < 0.75:
            # Target |xc / h| in [1.2e-4, 2.2e-4] => rel in [7e-9, 2.4e-8]
            xc_target = sgn * h_int * rng.uniform(1.2e-4, 2.2e-4)
            dx = -sgn * rng.choice([0.0002, 0.0003, 0.0004, 0.0005])
            ax = round(xc_target - dx * (0.5 / 0.35), 6)
            bx = round(ax + dx, 6)
        else:
            # Clearly outside snapping band: |xc / h| ~ 1e-3 .. 3e-3
            xc_target = sgn * h_int * rng.uniform(1.0e-3, 3.0e-3)
            dx = -sgn * rng.choice([0.0002, 0.0004, 0.0006])
            ax = round(xc_target - dx * (0.5 / 0.35), 6)
            bx = round(ax + dx, 6)

    return {"A": (ax, ay), "B": (bx, by), "h": h, "v": v}


def applies(p):
    h, v = p["h"], p["v"]
    if not (isinstance(h, float) or isinstance(v, float)):
        return False
    if h == v:
        return False
    ax, ay = float(p["A"][0]), float(p["A"][1])
    bx, by = float(p["B"][0]), float(p["B"][1])
    dx, dy = bx - ax, by - ay
    if dx == 0.0 or dy == 0.0:
        return False
    yv = v if dy > 0 else -v
    t = (yv - ay) / dy
    if t <= 0:
        return False
    xc = ax + t * dx
    rel = 0.5 * (xc / h) ** 2
    return rel < 3e-8 and (rel * v * abs(dx)) > 1e-12


def workaround(p):
    from sympy import Rational
    from sympy.geometry import Ellipse, Point2D, Ray, intersection

    def exact(val):
        return Rational(str(val))

    ray = Ray(Point2D(exact(p["A"][0]), exact(p["A"][1])),
              Point2D(exact(p["B"][0]), exact(p["B"][1])))
    ellipse = Ellipse(center=Point2D(0, 0), hradius=exact(p["h"]), vradius=exact(p["v"]))
    return len(intersection(ray, ellipse))
