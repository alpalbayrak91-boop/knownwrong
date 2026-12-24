from sympy import Line3D, Symbol

t = Symbol("t")
beam = Line3D((0, 0, 0), (0, 0, 1))
rail = Line3D((1, 1, 0), (1 + t, 1, 1))
gap = Line3D.distance(beam, rail)
print(gap.subs(t, 0))
