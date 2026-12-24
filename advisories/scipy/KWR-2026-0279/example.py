from scipy.signal import ss2tf

A = [[0, 1, 0], [0, 0, 1], [-3, -4, -2]]
B = [[0], [0], [1]]
C = [[5, 1, 0]]
D = [[0]]

num, den = ss2tf(A, B, C, D)
print("num:", num)
print("den:", den)
