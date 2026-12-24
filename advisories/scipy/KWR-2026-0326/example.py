import numpy as np
from scipy.stats import truncnorm

cuts = np.array([2.5, 3.0, 4.0])      # truncation points of three standard normals, in standard deviations
print(truncnorm.var(-cuts, cuts).round(4))
