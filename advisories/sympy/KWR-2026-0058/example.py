from sympy import MatrixSymbol

A = MatrixSymbol("A", 4, 4)
block = A[5:0:-1, 5:0:-1]
print(block.shape)
