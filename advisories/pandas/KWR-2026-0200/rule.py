import random


def sample(rng: random.Random):
    outer = rng.choice(["flat", "tbody", "implicit_tbody", "thead", "tfoot"])
    flavor = rng.choice(["bs4", "html5lib", "lxml"])
    has_thead = rng.choice([True, True, False])
    use_attrs = rng.choice([True, False])
    n_cols = rng.randint(1, 3)
    n_rows = rng.randint(1, 3)
    headers = ["H%d" % c for c in range(n_cols)] if has_thead else None
    rows = [[str(r * 10 + c + 1) for c in range(n_cols)] for r in range(n_rows)]
    foot_row = ["F%d" % c for c in range(n_cols)] if rng.random() < 0.25 else None
    return {
        "outer": outer,
        "has_thead": has_thead,
        "headers": headers,
        "rows": rows,
        "foot_row": foot_row,
        "flavor": flavor,
        "use_attrs": use_attrs,
    }


def applies(p):
    if p["flavor"] not in ("bs4", "html5lib"):
        return False
    outer = p["outer"]
    if outer == "flat":
        return False
    if outer in ("tbody", "implicit_tbody"):
        return bool(p["has_thead"] or p.get("foot_row"))
    if outer == "thead":
        # Inner always has at least one <tbody> row, which differs from outer <thead>.
        return True
    if outer == "tfoot":
        # Inner always has at least one <tbody> row, which differs from outer <tfoot>.
        return True
    return False


def workaround(p):
    from io import StringIO
    import pandas as pd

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
        html = inner
    elif outer == "implicit_tbody":
        html = "<table><tr><td>{}</td></tr></table>".format(inner)
    elif outer == "tbody":
        html = "<table><thead><tr><th>O</th></tr></thead><tbody><tr><td>{}</td></tr></tbody></table>".format(inner)
    elif outer == "thead":
        html = "<table><thead><tr><th>{}</th></tr></thead><tbody><tr><td>x</td></tr></tbody></table>".format(inner)
    else:
        html = "<table><tbody><tr><td>x</td></tr></tbody><tfoot><tr><td>{}</td></tr></tfoot></table>".format(inner)

    kw = {"flavor": "lxml"}
    if p.get("use_attrs", True):
        kw["attrs"] = {"id": "inner"}
        df = pd.read_html(StringIO(html), **kw)[0]
    else:
        df = pd.read_html(StringIO(html), **kw)[-1]
    return {
        "columns": [str(c) for c in df.columns],
        "rows": [[str(v) for v in row] for row in df.values.tolist()],
    }
