import pandas as pd

codes = pd.Series(["xbar", "bar", "foo", "xfoo"], dtype="string[pyarrow]")
print(codes.str.match(r"^foo|bar").tolist())
