import numpy as np

table = [[1, 2, 3, 4], [5, 6, 7, 8]]
left, right = np.array_split(table, 2, axis=1)
print(left.tolist(), right.tolist())
