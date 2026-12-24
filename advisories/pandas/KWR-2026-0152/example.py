import pandas as pd

bins = pd.IntervalIndex.from_tuples([(0, 2**32), (2**32, 2**64)])
print(bins.dtype, bins.left.dtype, bins.right.dtype)
