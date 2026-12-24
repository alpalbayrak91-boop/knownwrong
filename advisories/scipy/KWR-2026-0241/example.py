import numpy as np
from scipy.special import assoc_legendre_p

theta = np.linspace(0, np.pi, 5)
vals = assoc_legendre_p(2, 0, np.cos(theta), norm=True)[0]
print(np.round(vals, 4).tolist())
