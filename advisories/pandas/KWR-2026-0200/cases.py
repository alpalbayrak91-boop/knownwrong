"""pandas.read_html with flavor bs4/html5lib duplicates the header row of a nested table."""

OUTER = (
    "<table><thead><tr><th></th></tr></thead><tbody><tr><td>"
    "{inner}"
    "</td></tr></tbody></table>"
)


def inner_table(table_id, headers, rows):
    head = "".join("<th>{}</th>".format(h) for h in headers)
    body = "".join(
        "<tr>" + "".join("<td>{}</td>".format(c) for c in row) + "</tr>" for row in rows
    )
    return (
        '<table id="{id}"><thead><tr>{head}</tr></thead>'
        "<tbody>{body}</tbody></table>"
    ).format(id=table_id, head=head, body=body)


def cases():
    # Trigger: inner table with explicit thead/tbody nested in a cell of the outer tbody.
    nested_ab = OUTER.format(
        inner=inner_table("descendant", ["A", "B"], [["1", "2"]])
    )
    nested_xy = OUTER.format(
        inner=inner_table("descendant", ["X", "Y"], [["10", "20"], ["30", "40"]])
    )
    nested_one = OUTER.format(
        inner=inner_table("descendant", ["K"], [["7"]])
    )
    # Near misses: same inner table, but not nested inside another table.
    flat_ab = inner_table("descendant", ["A", "B"], [["1", "2"]])
    flat_xy = inner_table("descendant", ["X", "Y"], [["10", "20"], ["30", "40"]])
    flat_one = inner_table("descendant", ["K"], [["7"]])
    return [
        ("nested, bs4, 1 row", True, {"html": nested_ab, "flavor": "bs4"}),
        ("nested, html5lib, 2 rows", True, {"html": nested_xy, "flavor": "html5lib"}),
        ("nested, bs4, 1 column", True, {"html": nested_one, "flavor": "bs4"}),
        ("flat, bs4, 1 row", False, {"html": flat_ab, "flavor": "bs4"}),
        ("flat, html5lib, 2 rows", False, {"html": flat_xy, "flavor": "html5lib"}),
        ("flat, bs4, 1 column", False, {"html": flat_one, "flavor": "bs4"}),
    ]


def observed(p):
    from io import StringIO

    import pandas as pd

    df = pd.read_html(StringIO(p["html"]), flavor=p["flavor"], attrs={"id": "descendant"})[0]
    return {
        "columns": [str(c) for c in df.columns],
        "rows": [[str(v) for v in row] for row in df.values.tolist()],
    }


def expected(p):
    # The HTML spec defines <thead> as header cells and <tbody> as data rows, so the
    # table with id="descendant" has exactly the <th> texts as columns and the <td>
    # texts of its <tbody> rows as data. The outer layout table contributes nothing.
    # Parse the inner table's own thead/tbody directly from the payload string.
    html = p["html"]
    start = html.index('id="descendant"')
    inner = html[start:]
    thead = inner[inner.index("<thead>") + len("<thead>"): inner.index("</thead>")]
    tbody = inner[inner.index("<tbody>") + len("<tbody>"): inner.index("</tbody>")]

    def cells(chunk, tag):
        out = []
        pos = 0
        open_tag, close_tag = "<{}>".format(tag), "</{}>".format(tag)
        while True:
            i = chunk.find(open_tag, pos)
            if i < 0:
                break
            j = chunk.index(close_tag, i)
            out.append(chunk[i + len(open_tag): j])
            pos = j + len(close_tag)
        return out

    columns = cells(thead, "th")
    rows = []
    pos = 0
    while True:
        i = tbody.find("<tr>", pos)
        if i < 0:
            break
        j = tbody.index("</tr>", i)
        rows.append(cells(tbody[i:j], "td"))
        pos = j + len("</tr>")
    return {"columns": columns, "rows": rows}
