from sklearn.feature_selection import SelectFromModel
from sklearn.linear_model import ElasticNet

X = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]]
y = [12.0, -12.0, 4.0, -4.0, 1.0, -1.0]
sel = SelectFromModel(ElasticNet(l1_ratio=1.0, fit_intercept=False)).fit(X, y)
print(sel.threshold_, sel.get_support().tolist())
