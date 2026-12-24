from unittest.mock import patch
import pandas as pd

excel_copy = "item\tcolor\nchair\tred\n\tblue\ntable\tgreen\n"
with patch("pandas.io.clipboard.clipboard_get", return_value=excel_copy):
    df = pd.read_clipboard()
print(df.values.tolist())
