import numpy as np

# Reversed range from Monday back to Sunday should be -1 business day.
days = np.busday_count("2023-02-06", "2023-02-05")
print(days)
