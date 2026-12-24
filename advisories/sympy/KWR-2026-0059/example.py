from sympy import Sum, Symbol, expand, oo

k = Symbol("k")
s = Sum(1 / k - 1 / (k + 1), (k, 1, oo))
print(expand(s).doit())
