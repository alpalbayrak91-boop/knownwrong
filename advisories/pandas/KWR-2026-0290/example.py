import io, pandas as pd, xlwt

book = xlwt.Workbook()
ws = book.add_sheet("Sheet1")
rows = [[None, None, "Sales"], [None, None, "Q1"], ["Region", "City", None], ["North", None, 10], ["South", "B", 20]]
for r, row in enumerate(rows):
    for c, v in enumerate(row):
        if v is not None: ws.write(r, c, v)
buf = io.BytesIO(); book.save(buf)
print(pd.read_excel(io.BytesIO(buf.getvalue()), header=[0, 1], index_col=[0, 1], engine="xlrd").index.tolist())
