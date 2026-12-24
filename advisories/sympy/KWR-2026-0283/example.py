from sympy import Symbol, gcd

x = Symbol("x")
print(gcd(x - 4851, (x - 4851) * (2 * x + 1)))
