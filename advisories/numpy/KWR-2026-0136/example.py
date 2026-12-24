import numpy as np

indices = np.arange(8195, dtype=np.intp)[:, None].copy()
rows, cols = np.unravel_index(indices, (1000, 1000))
print(int(rows[8194, 0]), int(cols[8194, 0]))
