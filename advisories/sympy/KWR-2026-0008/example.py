from sympy import I, Q, Symbol, ask

x = Symbol("x", real=True)
print(ask(Q.real(I * x)), ask(Q.imaginary(I * x)))
