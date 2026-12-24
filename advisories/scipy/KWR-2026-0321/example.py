from scipy.special import fdtri

q = 5e-8
print(round(float(fdtri(1, 50000, 1.0 - q)), 4))
