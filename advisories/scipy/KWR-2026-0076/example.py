from scipy.special import nctdtr

for x in (-0.01, 0.0, 0.01):
    print(f"nctdtr(3000, 3, {x:+.2f}) = {nctdtr(3000.0, 3.0, x):.12f}")
