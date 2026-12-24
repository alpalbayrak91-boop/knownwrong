from scipy.stats import quantile

scores = [10, 20, 30]
counts = [2, 1, 1]

q = quantile(scores, 0.625, method="closest_observation", weights=counts)
print(f"weighted quantile = {q}")
