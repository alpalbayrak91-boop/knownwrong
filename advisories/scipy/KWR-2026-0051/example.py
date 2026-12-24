import numpy as np
from scipy import ndimage

image = np.array([65, 70, 75], dtype=np.int8)
labels = np.array([1, 1, 1])
print(ndimage.median(image, labels=labels, index=[1]))
