import sympy as sp

x = sp.Symbol("x")
pole = sp.Rational(3, 2) + sp.sqrt(3) * sp.I / 2
res = sp.residue(1 / (x**2 - 3 * x + 3), x, pole)
print(res)
