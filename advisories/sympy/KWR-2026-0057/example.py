from sympy import Abs, integrate, pi, sin, symbols

x = symbols("x")
area = integrate(Abs(sin(x)), (x, 0, 7 * pi))
print(area)
