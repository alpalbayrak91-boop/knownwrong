from sklearn.linear_model import LassoLarsIC

X = [[0.0], [1.0], [2.0], [3.0], [4.0], [5.0]]
y = [6.0, 7.0, 11.0, 14.0, 16.0, 21.0]
model = LassoLarsIC(criterion="aic").fit(X, y)
print([round(float(v), 3) for v in model.criterion_])
