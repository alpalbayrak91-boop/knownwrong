import numpy as np
from sklearn.decomposition import KernelPCA

rng = np.random.RandomState(0)
X = rng.randn(20, 3).astype(np.float32)
Z = KernelPCA(n_components=None, kernel="linear").fit_transform(X)
print(Z.shape)
