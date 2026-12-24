import polars as pl

df = pl.DataFrame({
    "ok": [False, True],
    "primary": [None, {"code": 200, "msg": "ok"}],
    "fallback": [{"code": 0, "msg": "default"}, {"code": 1, "msg": "other"}],
}, schema={"ok": pl.Boolean, "primary": pl.Struct({"code": pl.Int32, "msg": pl.String}),
           "fallback": pl.Struct({"code": pl.Int32, "msg": pl.String})})
print(df.select(pl.when("ok").then("primary").otherwise(pl.col("fallback").first()).alias("res"))["res"].to_list())
