import io
import polars as pl

df = pl.DataFrame({"text": ["hello", "", "world"]}).select(
    pl.when(pl.col("text") == "").then(None).otherwise(pl.concat_list(["text"])).alias("items")
)
buf = io.BytesIO()
df.write_parquet(buf)
buf.seek(0)
print(pl.read_parquet(buf)["items"].to_list())
