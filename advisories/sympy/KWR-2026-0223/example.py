from sympy import Eq, solve, symbols

# logistic growth, r = 1/2 and carrying capacity 100: at which sizes does the population stay constant?
N = symbols("N")
growth = N * (1 - N / 100) / 2
print("steady states:", solve(Eq(0, growth), N))
