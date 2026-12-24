from scipy.special import j0, jv

for x in (1e10, 1e16, -1e16):
    print(f"j0({x:.0e}) = {j0(x):.6e}")
print(f"jv(0, 1e16) = {jv(0, 1e16):.6e}")
