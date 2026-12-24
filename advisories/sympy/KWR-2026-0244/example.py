import sympy as sp

n = sp.Symbol("n")
f = sp.Function("f")
sol = sp.rsolve(sp.Eq(f(n + 1) - 2 * f(n), 1 - n), f(n))
print(sol)
