from sympy import Q, Symbol, ask

x, y = Symbol("x"), Symbol("y")
print(ask(Q.integer(x / y), Q.integer(x) & Q.integer(y)),
      ask(Q.integer(x ** y), Q.integer(x) & Q.integer(y)))
