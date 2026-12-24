import sympy as sp

x = sp.Symbol("x", real=True)
f = sp.integrate(sp.cos(x) / (4 + sp.sin(x) ** 2), x, manual=True)
print(f)
