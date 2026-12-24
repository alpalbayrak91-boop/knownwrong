from sklearn.metrics import normalized_mutual_info_score

labels_true = [0] * 469
labels_pred = [1] + [0] * 468
score = normalized_mutual_info_score(labels_true, labels_pred, average_method="min")
print(score)
