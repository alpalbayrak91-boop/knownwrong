import numpy as np
from scipy.ndimage import zoom

x = np.array([[0.1, 0.2, 0.3], [0.7, 0.9, 1.1]])
y = zoom(x, 1)
print(np.array_equal(x, y), float(np.max(np.abs(x - y))))
