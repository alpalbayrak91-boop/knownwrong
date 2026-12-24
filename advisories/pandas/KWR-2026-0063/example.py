import pandas as pd

scores = pd.DataFrame({"judge_a": [1, 2, 1, 3], "judge_b": [2, 1, 3, 4]})
print(scores.corr(method="kendall"))
