import polars as pl

readings = pl.DataFrame({"temp": [1.5, 2.5, 3.5]})
print(readings.write_csv(separator=";", float_scientific=True, decimal_comma=True))
