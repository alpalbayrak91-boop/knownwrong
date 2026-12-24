import io
import pandas as pd

csv_text = 'id,amount,date\n1,"1.234",20200101\n'
df = pd.read_csv(
    io.StringIO(csv_text),
    engine="python",
    usecols=["amount", "date"],
    parse_dates=["date"],
    thousands=".",
)
print(df["amount"].tolist())
