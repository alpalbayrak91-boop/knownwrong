from sklearn.metrics import f1_score

y_true = [0, 0, 1, 1]
y_pred = [1, 1, 0, 0]
print(f1_score(y_true, y_pred, zero_division=1))
