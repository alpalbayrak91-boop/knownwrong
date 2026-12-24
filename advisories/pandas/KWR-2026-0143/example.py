import pandas as pd

# Valid non-overlapping intervals: (5, 10] and empty (5, 5]
windows = pd.IntervalIndex.from_arrays([5, 5], [10, 5], closed="right")
print(windows.is_overlapping)
