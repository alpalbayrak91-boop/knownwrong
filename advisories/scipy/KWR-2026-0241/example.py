import numpy as np
from scipy.special import assoc_legendre_p

# Normalized zonal Legendre polynomial P_2^0(cos(theta)) at the poles (theta=0, pi).
theta = np.array([0.0, np.pi / 2, np.pi])
p = assoc_legendre_p(2, 0, np.cos(theta), norm=True)
print(np.round(p[0], 6))
