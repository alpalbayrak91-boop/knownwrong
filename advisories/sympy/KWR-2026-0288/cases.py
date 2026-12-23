"""Line3D.distance omits the parallel-line case when symbolic parallelism is undecided."""
import math
from fractions import Fraction


def cases():
    return [
        ("three symbolic direction components, distinct parallel specialization", True,
         {"p1": [0, 0, 0], "d1": ["x", "y", "z"],
          "p2": [0, 0, 1], "d2": [1, 1, 1],
          "values": {"x": 1, "y": 1, "z": 1}}),
        ("one undecided direction component, distinct parallel specialization", True,
         {"p1": [0, 0, 0], "d1": ["x", 1, 1],
          "p2": [0, 0, 1], "d2": [1, 1, 1],
          "values": {"x": 1}}),
        ("planar directions, distinct parallel specialization", True,
         {"p1": [0, 0, 0], "d1": ["x", "y", 0],
          "p2": [0, 1, 1], "d2": [1, 1, 0],
          "values": {"x": 1, "y": 1}}),
        ("coincident parallel specialization, distance is zero", False,
         {"p1": [0, 0, 0], "d1": ["x", "y", "z"],
          "p2": [0, 0, 0], "d2": [1, 1, 1],
          "values": {"x": 1, "y": 1, "z": 1}}),
        ("same symbolic lines, nonparallel specialization", False,
         {"p1": [0, 0, 0], "d1": ["x", "y", "z"],
          "p2": [0, 0, 1], "d2": [1, 1, 1],
          "values": {"x": 2, "y": 3, "z": 5}}),
        ("same single-symbol lines, nonparallel specialization", False,
         {"p1": [0, 0, 0], "d1": ["x", 1, 1],
          "p2": [0, 0, 1], "d2": [1, 1, 1],
          "values": {"x": 2}}),
        ("same planar directions, nonparallel specialization", False,
         {"p1": [0, 0, 0], "d1": ["x", "y", 0],
          "p2": [0, 1, 1], "d2": [1, 1, 0],
          "values": {"x": 2, "y": 3}}),
    ]


def observed(p):
    from sympy import Line, Point3D, sympify

    def point(coords):
        return Point3D(*[sympify(c) for c in coords])

    p1, p2 = point(p["p1"]), point(p["p2"])
    d1 = [sympify(c) for c in p["d1"]]
    d2 = [sympify(c) for c in p["d2"]]
    q1 = Point3D(*[p1[i] + d1[i] for i in range(3)])
    q2 = Point3D(*[p2[i] + d2[i] for i in range(3)])
    result = Line(p1, q1).distance(Line(p2, q2))

    # Specialize only after distance(), exposing whether its symbolic result
    # contains both the parallel and nonparallel cases.
    substitutions = {sympify(name): value
                     for name, value in p["values"].items()}
    return float(result.subs(substitutions))


def expected(p):
    # With w = p2-p1 and directions u and v, nonparallel lines have distance
    # |w.dot(u.cross(v))| / |u.cross(v)|. If the directions are parallel, the
    # distance is instead |w.cross(u)| / |u|; this is zero only for coincident
    # lines, not for every pair of parallel lines.
    def number(value):
        if isinstance(value, str):
            return Fraction(p["values"][value])
        return Fraction(value)

    def cross(a, b):
        return [a[1] * b[2] - a[2] * b[1],
                a[2] * b[0] - a[0] * b[2],
                a[0] * b[1] - a[1] * b[0]]

    p1 = [number(c) for c in p["p1"]]
    p2 = [number(c) for c in p["p2"]]
    u = [number(c) for c in p["d1"]]
    v = [number(c) for c in p["d2"]]
    w = [p2[i] - p1[i] for i in range(3)]

    normal = cross(u, v)
    normal_squared = sum(c * c for c in normal)
    if normal_squared:
        triple = sum(w[i] * normal[i] for i in range(3))
        return float(abs(triple)) / math.sqrt(float(normal_squared))

    offset = cross(w, u)
    return (math.sqrt(float(sum(c * c for c in offset))) /
            math.sqrt(float(sum(c * c for c in u))))
