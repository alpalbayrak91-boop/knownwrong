import pandas as pd
import pyarrow as pa

df = pd.DataFrame({
    "country": pd.Series(["US", "CA"], dtype=pd.ArrowDtype(pa.string())),
    "tier": pd.Series(["pro", None], dtype=pd.ArrowDtype(pa.dictionary(pa.int32(), pa.utf8()))),
})
print(df.value_counts(dropna=False))
