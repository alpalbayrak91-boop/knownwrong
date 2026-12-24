from sympy import Abs, Q, Symbol, ask

x = Symbol("x")
print(ask(Q.integer(Abs(x)), ~Q.integer(x)),
      ask(Q.integer(Abs(x)), Q.imaginary(x)))
