"""DuckDB path helpers for reading normalized CRSP partitions."""


def sql_literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def parquet_sql(paths):
    return "read_parquet([" + ",".join(sql_literal(p) for p in paths) + "], hive_partitioning=false)"
