from sympy import Symbol
from sympy.parsing.sympy_parser import (
    implicit_multiplication_application,
    parse_expr,
    standard_transformations,
)

x = Symbol("x", real=True)
trans = standard_transformations + (implicit_multiplication_application,)
expr = parse_expr("x(1 + 2*x)", transformations=trans, local_dict={"x": x})
print(expr.subs(x, 2))
