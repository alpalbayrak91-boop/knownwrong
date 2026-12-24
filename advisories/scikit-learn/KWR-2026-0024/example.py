import numpy as np
from sklearn.manifold import MDS

X = np.eye(6, dtype=float)
model = MDS(n_components=3, init="classical_mds", n_init=1, random_state=0)
Z = model.fit_transform(X)
print(Z.shape)
