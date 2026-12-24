import pandas as pd

sales = pd.DataFrame(
    [[10, 20, 30, 40], [15, 25, 35, 45], [20, 30, 40, 50]],
    columns=["region", "q1", "q2", "q3"],
)
adj = pd.DataFrame([[5, 6], [7, 8]], columns=["q1", "q4"], index=[0, 2])
sales.loc[[True, False, True], ["q1", "bonus", "q1"]] = adj
print([sales.iloc[:, i].tolist() for i in range(sales.shape[1])])
