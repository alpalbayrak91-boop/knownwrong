import sympy as sp

x = sp.Symbol("x")
f = (1 - 1 / x) ** x
slope_at_1 = sp.limit(sp.diff(f, x), x, 1, dir="+")
print(slope_at_1)
