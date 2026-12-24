import pandas as pd

idx = pd.MultiIndex.from_tuples([("A", float("nan")), ("A", 2.0)])
query = pd.MultiIndex.from_tuples([("A", 1.0), ("A", 2.0)])
# Absent tuple ("A", 1.0) wrongly maps to position 0 (the NaN row) instead of -1
print(idx.get_indexer(query).tolist())
