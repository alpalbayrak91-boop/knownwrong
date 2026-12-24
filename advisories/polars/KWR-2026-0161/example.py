import polars as pl

regions = pl.LazyFrame({
    "region": ["north", "south", "north", "west", "east"],
})
recent_regions = regions.unique().tail(10).collect()
print(recent_regions)
