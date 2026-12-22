"""polars write_csv accumulates scientific float text when decimal_comma=True."""


def cases():
    return [
        ("three floats, both flags", True,
         {"cols": {"a": [1.5, 2.5, 3.5]}, "sci": True, "comma": True, "sep": ";"}),
        ("two floats, both flags", True,
         {"cols": {"a": [0.25, 4.0]}, "sci": True, "comma": True, "sep": ";"}),
        ("two columns, both flags", True,
         {"cols": {"a": [1.5, 2.5], "b": [10.0, 20.0]},
          "sci": True, "comma": True, "sep": ";"}),
        ("scientific only, no comma", False,
         {"cols": {"a": [1.5, 2.5, 3.5]}, "sci": True, "comma": False, "sep": ";"}),
        ("comma only, no scientific", False,
         {"cols": {"a": [1.5, 2.5, 3.5]}, "sci": False, "comma": True, "sep": ";"}),
        ("neither flag", False,
         {"cols": {"a": [1.5, 2.5, 3.5]}, "sci": False, "comma": False, "sep": ";"}),
    ]


def observed(p):
    import polars as pl
    df = pl.DataFrame(p["cols"])
    return df.write_csv(
        float_scientific=p["sci"],
        decimal_comma=p["comma"],
        separator=p["sep"],
    )


def scientific(value):
    # The case values are positive and nonzero. Start with Python's shortest
    # round-tripping decimal and move its point to leave one leading digit.
    text = repr(float(value)).lower()
    mantissa, marker, exponent_text = text.partition("e")
    exponent = int(exponent_text) if marker else 0
    whole, _, fraction = mantissa.partition(".")
    digits = whole + fraction
    first = next(i for i, digit in enumerate(digits) if digit != "0")
    exponent += len(whole) - first - 1
    digits = digits[first:].rstrip("0")
    mantissa = digits[0] + ("." + digits[1:] if len(digits) > 1 else "")
    return mantissa + "e" + str(exponent)


def expected(p):
    # CSV output has one header followed by each input row exactly once.
    # float_scientific writes mantissa + "e" + an unpadded integer exponent;
    # decimal_comma means "use a comma as decimal separator instead of a point".
    names = list(p["cols"])
    row_count = len(p["cols"][names[0]])
    lines = [p["sep"].join(names)]
    for i in range(row_count):
        fields = []
        for name in names:
            value = float(p["cols"][name][i])
            text = scientific(value) if p["sci"] else repr(value)
            if p["comma"]:
                text = text.replace(".", ",")
            fields.append(text)
        lines.append(p["sep"].join(fields))
    return "\n".join(lines) + "\n"
