"""pandas.read_html with bs4/html5lib must scope thead/tbody/tfoot selectors to the inner table."""


def _build_html(p):
    head_html = ""
    if p["has_thead"]:
        head_cells = "".join("<th>{}</th>".format(h) for h in p["headers"])
        head_html = "<thead><tr>{}</tr></thead>".format(head_cells)
    body_rows = "".join(
        "<tr>" + "".join("<td>{}</td>".format(c) for c in row) + "</tr>"
        for row in p["rows"]
    )
    body_html = "<tbody>{}</tbody>".format(body_rows)
    foot_html = ""
    if p.get("foot_row"):
        foot_cells = "".join("<td>{}</td>".format(c) for c in p["foot_row"])
        foot_html = "<tfoot><tr>{}</tr></tfoot>".format(foot_cells)
    inner = '<table id="inner">{}{}{}</table>'.format(head_html, body_html, foot_html)

    outer = p["outer"]
    if outer == "flat":
        return inner
    if outer == "implicit_tbody":
        return "<table><tr><td>{}</td></tr></table>".format(inner)
    if outer == "tbody":
        return "<table><thead><tr><th>O</th></tr></thead><tbody><tr><td>{}</td></tr></tbody></table>".format(inner)
    if outer == "thead":
        return "<table><thead><tr><th>{}</th></tr></thead><tbody><tr><td>x</td></tr></tbody></table>".format(inner)
    if outer == "tfoot":
        return "<table><tbody><tr><td>x</td></tr></tbody><tfoot><tr><td>{}</td></tr></tfoot></table>".format(inner)
    raise ValueError("unknown outer: {}".format(outer))


def cases():
    return [
        ("outer tbody, inner thead+tbody, bs4", True, {
            "outer": "tbody",
            "has_thead": True,
            "headers": ["A", "B"],
            "rows": [["1", "2"]],
            "foot_row": None,
            "flavor": "bs4",
            "use_attrs": True,
        }),
        ("outer implicit tbody, inner thead+tbody, html5lib, no attrs", True, {
            "outer": "implicit_tbody",
            "has_thead": True,
            "headers": ["X", "Y"],
            "rows": [["10", "20"], ["30", "40"]],
            "foot_row": None,
            "flavor": "html5lib",
            "use_attrs": False,
        }),
        ("outer thead, inner tbody, bs4", True, {
            "outer": "thead",
            "has_thead": True,
            "headers": ["K", "V"],
            "rows": [["7", "8"]],
            "foot_row": None,
            "flavor": "bs4",
            "use_attrs": True,
        }),
        ("outer tbody, inner tbody only, bs4", False, {
            "outer": "tbody",
            "has_thead": False,
            "headers": None,
            "rows": [["1", "2"], ["3", "4"]],
            "foot_row": None,
            "flavor": "bs4",
            "use_attrs": True,
        }),
        ("flat table, inner thead+tbody, bs4", False, {
            "outer": "flat",
            "has_thead": True,
            "headers": ["A", "B"],
            "rows": [["1", "2"]],
            "foot_row": None,
            "flavor": "bs4",
            "use_attrs": True,
        }),
        ("outer tbody, inner thead+tbody, lxml", False, {
            "outer": "tbody",
            "has_thead": True,
            "headers": ["A", "B"],
            "rows": [["1", "2"]],
            "foot_row": None,
            "flavor": "lxml",
            "use_attrs": True,
        }),
    ]


def observed(p):
    from io import StringIO
    import pandas as pd

    html = _build_html(p)
    kw = {"flavor": p["flavor"]}
    if p.get("use_attrs", True):
        kw["attrs"] = {"id": "inner"}
        df = pd.read_html(StringIO(html), **kw)[0]
    else:
        tables = pd.read_html(StringIO(html), **kw)
        df = tables[-1]
    return {
        "columns": [str(c) for c in df.columns],
        "rows": [[str(v) for v in row] for row in df.values.tolist()],
    }


def expected(p):
    # Inner table columns come from its own <thead> (or RangeIndex 0..n-1 if absent).
    # Data rows come from its own <tbody>, followed by its own <tfoot> if present.
    rows = [list(r) for r in p["rows"]]
    if p.get("foot_row"):
        rows.append(list(p["foot_row"]))
    if p["has_thead"]:
        columns = list(p["headers"])
    else:
        columns = [str(i) for i in range(len(p["rows"][0]))]
    return {"columns": columns, "rows": rows}
