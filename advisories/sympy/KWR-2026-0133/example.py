from sympy import symbols
from sympy.geometry import Circle

x, y = symbols("x y")
eq = 2 * x**2 - 4 * x + 2 * y**2 - 16
c = Circle(eq)
print(c.center, c.radius)
