import pandas as pd
import pyarrow as pa

dt = pd.ArrowDtype(pa.dictionary(pa.int32(), pa.string()))
part1 = pd.Series(["us-east", "us-west"], dtype=dt)
part2 = pd.Series(["eu-west"], dtype=dt)
regions = pd.concat([part1, part2], ignore_index=True)
codes, uniques = regions.factorize()
print(codes.tolist(), uniques.tolist())
