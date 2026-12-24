from sympy import symbols

# field of a point charge on its axis, plus a uniform background field
q, r, background = symbols("q r background")
field = background + q / r**2
for distance in (2, 1, 0):
    print(distance, field.evalf(4, subs={q: 3, r: distance, background: 0.5}))
