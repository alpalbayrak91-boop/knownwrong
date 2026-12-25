from scipy.sparse import csc_matrix

m = csc_matrix([[1.0, 0.1], [1.0, 1.0]])
print(m.argmin())
