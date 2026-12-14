import duckdb
import numpy as np
import pandas as pd

# Task 1
DATA = "exercises/duckdb/work/data"
con = duckdb.connect()  # in-memory database

rel = con.sql("select 42 as x")      # a relation: a query, not yet a result
rel.fetchall()                     # list of tuples
rel.df()                             # pandas DataFrame
con.execute("select ? + 1", [41]).fetchall()   # parameters with ?
# rel.fetchone() Relations no longer have fetchone(): a relation keeps no result between calls, so every call runs it again. Use rel.limit(1).fetchall() instead.
print(rel.limit(1).fetchall())  # get the first row of the relation
print(rel.fetchall() == [(42,)])

# Task 2
# Build a DataFrame of 1,000 parts with a seeded NumPy generator: Id (0 to 999), line (integer 0 to 3), and v (normal floats, with about 30% set to np.nan).
rng = np.random.default_rng(42)
df = pd.DataFrame({
    "Id": np.arange(1000),
    "line": rng.integers(0, 4, 1000),
    "v": rng.normal(0, 1, 1000)
})
df.loc[rng.random(1000) < 0.3, "v"] = np.nan  # set about 30% of v to NaN

# DuckDB finds the DataFrame by its Python variable name (`df`) inside the SQL.
# count(v) skips NULLs; pandas NaN arrives in DuckDB as NULL.
cnt = con.sql("""
    select line, count(*) as n_rows, count(v) as n_v
    from df
    group by line
    order by line
""").df()
print(cnt)

expected = df.groupby("line")["v"].count()
assert (cnt["n_v"].to_numpy() == expected.to_numpy()).all()
assert (cnt["n_v"] < cnt["n_rows"]).all()

# Task 3
con.execute("""
        copy (select * from df) to 'data/parts.parquet' (format parquet)
        """)
con.execute("""
            copy (select * from df) to 'data/parts.csv' (header)
            """)
df.to_parquet("data/parts.parquet")
df.to_csv("data/parts.csv", header=True)

df1 = con.sql("select * from read_parquet('data/parts.parquet')").df()
df2 = con.sql("select * from read_csv_auto('data/parts.csv')").df()
assert df1.shape[0] == df2.shape[0]
expected_1 = df1.groupby("line")["v"].count()
expected_2 = df2.groupby("line")["v"].count()
assert (cnt["n_v"].to_numpy() == expected_1.to_numpy()).all()
assert (cnt["n_v"].to_numpy() == expected_2.to_numpy()).all()


# Task 4
def print_execute(con, query):
    print(f"Executing query:\n{query}")
    result = con.execute(query).fetchall()
    print(f"Result:\n{result}\n")
    return result
print_execute(con, "describe select * from 'data/parts.parquet'")
print_execute(con, "select * from parquet_schema('data/parts.parquet')")
print_execute(con, "select path_in_schema, num_values, stats_null_count from parquet_metadata('data/parts.parquet')")

# Task 5 
df_summarize = con.sql("summarize select * from 'data/parts.parquet'").df()
count_v = df_summarize.loc[df_summarize["column_name"] == "v", "count"].values[0]
assert count_v == len(df) # in duckdb 2.0.1, summarize counts all rows, not just non-null values, so count_v should equal len(df)

# Task 6
# Open duckdb.connect("exercises/duckdb/work/data/ex01.duckdb"), create a table from your DataFrame, close the connection, reopen it, and query the table.
con.close()
con = duckdb.connect("data/ex01.duckdb")
con.execute("create table parts as select * from df")
con.close()
con = duckdb.connect("data/ex01.duckdb")
print_execute(con, "select count(*) from parts")

# Explain in plain English
# What is the difference between con.sql(...) and con.execute(...)? When does each one run the query?
#-> con.sql(...) creates a relation object that represents the query, but does not execute it immediately. The query is executed when you call methods like fetchall() or df() on the relation. On the other hand, con.execute(...) runs the query immediately and returns a result set that can be fetched right away.

# Why did count(v) differ from count(*) in task 2, and why does that matter
# for a table where 80% of values are missing?
# -> count(v) counts only non-null values, while count(*) counts every row,
# regardless of whether v is null. This matters because most production
# measurements may be missing while row counts remain high.

# What does summarize's count column actually count?
# -> It counts the total number of rows in the summarized input, including rows
# whose value is null. In this exercise, DuckDB 2.0.1 reports the row count for v.