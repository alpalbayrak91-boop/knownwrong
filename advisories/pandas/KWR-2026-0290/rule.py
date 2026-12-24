import random


def sample(rng: random.Random):
    func = rng.choice(["read_excel", "read_excel", "ExcelFile.parse"])
    header = rng.choice([[0, 1], [0, 1], [0, 1, 2], [1, 2], 0, [0]])
    n_idx = rng.choice([1, 2, 2, 3])
    if n_idx == 1 and rng.random() < 0.4:
        index_col = 0
    else:
        index_col = list(range(n_idx))

    n_data_cols = 2
    total_cols = n_idx + n_data_cols
    has_names_row = isinstance(header, list) and len(header) > 1
    h_list = header if isinstance(header, list) else [header]
    rows = []
    for r in range(max(h_list) + 1):
        if r not in h_list:
            rows.append(["meta"] + [None] * (total_cols - 1))
        elif has_names_row:
            rows.append([None] * n_idx + ["H%d_%d" % (r, c) for c in range(n_data_cols)])
        else:
            rows.append(["I%d" % c for c in range(n_idx)] + ["H%d" % c for c in range(n_data_cols)])

    if has_names_row:
        names_row = [
            (None if rng.random() < 0.25 else "L%d" % c) for c in range(n_idx)
        ] + [None] * n_data_cols
        rows.append(names_row)

    n_rows = rng.randint(2, 4)
    for r in range(n_rows):
        idx_vals = []
        for c in range(n_idx):
            blank_prob = 0.45 if r == 0 else 0.3
            idx_vals.append(None if rng.random() < blank_prob else "v%d_%d" % (r, c))
        data_vals = [r * 10 + c + 1 for c in range(n_data_cols)]
        rows.append(idx_vals + data_vals)

    return {
        "func": func,
        "header": header,
        "index_col": index_col,
        "rows": rows,
    }


def applies(p):
    header = p["header"]
    index_col = p["index_col"]
    if not (isinstance(header, list) and len(header) > 1):
        return False
    if not isinstance(index_col, list) or len(index_col) == 0:
        return False
    names_row = p["rows"][max(header) + 1]
    first_data = p["rows"][max(header) + 2]
    return any(names_row[c] is not None and first_data[c] is None for c in index_col)


def workaround(p):
    import io
    import xlwt
    import pandas as pd

    book = xlwt.Workbook()
    sheet = book.add_sheet("Sheet1")
    for r, row in enumerate(p["rows"]):
        for c, value in enumerate(row):
            if value is not None:
                sheet.write(r, c, value)
    stream = io.BytesIO()
    book.save(stream)
    raw = stream.getvalue()

    header = p["header"]
    index_col = p["index_col"]
    if p.get("func") == "ExcelFile.parse":
        df = pd.ExcelFile(io.BytesIO(raw), engine="xlrd").parse(header=header, index_col=None)
    else:
        df = pd.read_excel(io.BytesIO(raw), header=header, index_col=None, engine="xlrd")
    # Drop the index-names row, forward-fill only within data rows, then read index columns.
    data = df.iloc[1:].reset_index(drop=True)
    idx_cols = [data.columns[c] for c in index_col]
    idx_frame = data[idx_cols].ffill()
    return [[None if pd.isna(v) else str(v) for v in row] for row in idx_frame.values.tolist()]
