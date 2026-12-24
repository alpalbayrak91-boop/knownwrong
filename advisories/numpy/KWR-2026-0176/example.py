import numpy as np

reading = np.array([[1.0, 2.0, 3.0]])
cov = np.cov(reading, rowvar=False, ddof=0)
print(cov)
