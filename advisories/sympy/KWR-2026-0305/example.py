import sympy as sp

x = sp.Symbol("x")
expr = x / (x - 1) - 1 / (x - 1) - 1
print(sp.solveset(expr, x, domain=sp.S.Reals))
