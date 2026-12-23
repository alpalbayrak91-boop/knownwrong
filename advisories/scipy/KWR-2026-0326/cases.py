"""truncnorm.var is wrong for multi-element array-valued truncation bounds."""
import math


def cases():
    return [
        ("variance for two different intervals", True,
         {"a": [-1.0, -1.0], "b": [2.0, 1.0],
          "loc": 0.0, "scale": 1.0}),
        ("variance for another pair of intervals", True,
         {"a": [-2.0, 0.0], "b": [1.0, 2.0],
          "loc": 0.0, "scale": 1.0}),
        ("variance for two wide intervals", True,
         {"a": [-3.0, -2.0], "b": [3.0, 2.0],
          "loc": 0.0, "scale": 1.0}),
        ("entirely scalar arguments", False,
         {"a": -1.0, "b": 1.0, "loc": 0.0, "scale": 1.0}),
        ("one-element array bounds", False,
         {"a": [-1.0], "b": [2.0], "loc": 0.0, "scale": 1.0}),
        ("one-element array bounds with non-unit scalar scale", False,
         {"a": [-1.0], "b": [2.0], "loc": 0.0, "scale": 2.0}),
    ]


def observed(p):
    from scipy.stats import truncnorm
    value = truncnorm.var(p["a"], p["b"], loc=p["loc"], scale=p["scale"])
    vector = any(isinstance(p[key], list)
                 for key in ("a", "b", "loc", "scale"))
    return value.tolist() if vector else float(value)


def standard_variance(a, b):
    # For a standard normal X truncated to [a, b], write Z = Phi(b)-Phi(a).
    # Its density gives E[X] = (phi(a)-phi(b))/Z and
    # Var[X] = 1 + (a*phi(a)-b*phi(b))/Z - E[X]**2.
    root_two_pi = math.sqrt(2.0 * math.pi)
    pdf_a = math.exp(-0.5 * a * a) / root_two_pi
    pdf_b = math.exp(-0.5 * b * b) / root_two_pi
    cdf_a = 0.5 * (1.0 + math.erf(a / math.sqrt(2.0)))
    cdf_b = 0.5 * (1.0 + math.erf(b / math.sqrt(2.0)))
    z = cdf_b - cdf_a
    mean = (pdf_a - pdf_b) / z
    return 1.0 + (a * pdf_a - b * pdf_b) / z - mean * mean


def expected(p):
    keys = ("a", "b", "loc", "scale")
    vector = any(isinstance(p[key], list) for key in keys)
    size = 1
    for key in keys:
        if isinstance(p[key], list):
            size = max(size, len(p[key]))

    result = []
    for i in range(size):
        a = p["a"][i] if isinstance(p["a"], list) else p["a"]
        b = p["b"][i] if isinstance(p["b"], list) else p["b"]
        scale = (p["scale"][i] if isinstance(p["scale"], list)
                 else p["scale"])
        # SciPy's convention is Y = loc + scale*X, so loc does not affect
        # the variance and Var(Y) = scale**2 * Var(X).
        result.append(scale * scale * standard_variance(a, b))

    return result if vector else result[0]
