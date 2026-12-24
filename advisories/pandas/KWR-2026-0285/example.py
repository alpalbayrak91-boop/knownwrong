import pandas as pd

notes = pd.Series(["alpha", "beta", "gamma"], dtype="string")
print(notes.memory_usage(index=False, deep=False), notes.memory_usage(index=False, deep=True))
