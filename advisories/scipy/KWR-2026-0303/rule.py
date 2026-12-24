import math
import random

EPS = 2.220446049250313e-16
THRESH = 1.0 / EPS

right_by_chance = True
limits = (
    "For j0, y0, and j1, phase error grows gradually as O(|x|*eps) across 1e10..1/eps "
    "(and jv/yv switch to the broken path around 2.25e15); the rule tests the clean "
    "complete-phase-loss threshold |x| >= 1/eps against small/moderate |x| <= 1e10. "
    "Note that y1 and yv(1, x) remain broken in 1.18.0+ and are excluded here."
)


def sample(rng: random.Random):
    fn = rng.choice(["j0", "y0", "j1", "jv0", "jv1", "yv0"])
    regime = rng.choice(["huge", "moderate", "small"])
    if regime == "huge":
        ax = 10.0 ** rng.uniform(math.log10(THRESH), 19.0)
    elif regime == "moderate":
        ax = 10.0 ** rng.uniform(6.0, 10.0)
    else:
        ax = rng.uniform(0.5, 10.0)
    if fn in ("j0", "j1", "jv0", "jv1") and rng.random() < 0.4:
        x = -ax
    else:
        x = ax
    return {"func": fn, "x": x}


def applies(p):
    return abs(p["x"]) >= THRESH


def workaround(p):
    fn, x = p["func"], p["x"]
    ax = abs(x)
    scale = math.sqrt(1.0 / (math.pi * ax))
    if fn in ("j0", "jv0"):
        return scale * (math.cos(ax) + math.sin(ax))
    if fn in ("y0", "yv0"):
        return scale * (math.sin(x) - math.cos(x))
    val = scale * (math.sin(ax) - math.cos(ax))
    return -val if x < 0.0 else val
