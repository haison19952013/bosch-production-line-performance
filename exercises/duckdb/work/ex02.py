import duckdb
import numpy as np
import pandas as pd

# 200,000 parts, Id 0 to 199,999
# line: integer 0 to 3
# Response: 1 with probability 0.006, else 0 (store as int8)
# f1: normal float, about 70% set to np.nan
rng = np.random.default_rng(42)
num_rows = 200_000
df = pd.DataFrame({
    "Id": np.arange(num_rows),
    "line": rng.integers(0, 4, num_rows),
    "Response": rng.choice([0, 1], size=num_rows, p=[0.994, 0.006]).astype(np.int8),
    "f1": rng.normal(0, 1, num_rows)
})
df.loc[rng.random(num_rows) < 0.7, "f1"] = np.nan  # set about 70% of f1 to NaN
con = duckdb.connect()  # in-memory database
con.sql("create table parts as select * from df")

# Task 1
def print_execute(con, query, n_heads = 5):
    print(f"Executing query:\n{query}")
    result = con.execute(query).df()
    print(f"Result:\n{result.head(n_heads)}\n")
    return result
print_execute(con, "select * from range(3)")
print_execute(con, "select * from generate_series(1, 3)")
print_execute(con, "select range(3), generate_series(1, 3)")


# Task 2
print_execute(con, """
            select line, count(*) filter (where Response = 1) / count(*) as p_response, count(f1) / count(*) as p_f1
            from parts group by all order by all
""")

# Task 3
con.execute("""
            create table visits as
            select Id, s as station from parts, range(24) r(s)
            where hash(Id, s) % 10 < 4
            """)
print_execute(con, "select count(*) from parts anti join visits using (Id)")
# parts: Id, line, Response, f1
# visits: Id, station
## (a) In a CTE, count visits and failures per station. Select from the CTE.
sql = """ with station_counts as (
    select station, count(*) as n_visits, sum(Response) as n_failures
    from visits left join parts on visits.Id = parts.Id
    group by station
)
select * from station_counts
"""
print_execute(con, sql)
## (b) Find parts with no visits at all, with an anti join.
sql = """select * from parts anti join visits using (Id)"""
print_execute(con, sql)

# Task 4
# (a) using sample 10% (bernoulli, 42) on the passes, union all the failures.
sql = """with sample as (
    select * from visits where ID in (select Id from parts where Response = 1)
union all
select * from visits where ID in (select Id from parts where Response = 0)
USING sample 10% (bernoulli, 42)
),
cnt_sample as (
    select ID, count(*) as cnt_sample from sample group by ID
),
cnt_visits as (
    select ID, count(*) as cnt_visits from visits group by ID
)
select * from cnt_sample
join cnt_visits using (ID)
where cnt_sample != cnt_visits
"""
print_execute(con, sql)

# (b) where Response = 1 or hash(Id) % 10 = 0.
sql = """with sample as (
    select * from visits where ID in (select Id from parts where Response = 1)
    union all
    select * from visits where ID in (select Id from parts where Response = 0)
    and hash(Id) % 10 = 0 
),
cnt_sample as (
    select ID, count(*) as cnt_sample from sample group by ID
),
cnt_visits as (
    select ID, count(*) as cnt_visits from visits group by ID
)
select * from cnt_sample
join cnt_visits using (ID)
where cnt_sample != cnt_visits
"""
print_execute(con, sql)

# Task 5
sql = """
copy (select i as Id,
        case when i > 50000 and i % 7 = 0 then (i % 100) / 10.0 end as a
      from range(100000) t(i))
to 'data/sparse.csv' (header)
"""
print_execute(con, sql)

# (a) describe select * from read_csv(...) and note the type of a.
sql = """describe select * from read_csv('data/sparse.csv')"""
print_execute(con, sql)
# (b) Compute max(a). Is it a number?
sql = """select max(a) from read_csv('data/sparse.csv')"""
print_execute(con, sql)
# (c) Read again with types = {'a': 'DOUBLE'} and recompute.
sql = """select max(a) from read_csv('data/sparse.csv', types={'a': 'DOUBLE'})"""
print_execute(con, sql)
# (d) Read with all_varchar = true and describe again.
sql = """describe select * from read_csv('data/sparse.csv', all_varchar=true)"""
print_execute(con, sql)

# Task 6    
# Build a small Bosch-style wide table with NumPy: 1,000 parts, 12 feature columns named L{line}_S{station}_F{feature}, for example L0_S0_F0, L0_S0_F2, L0_S1_F4, ... across two lines and six stations, about 80% NaN.
features = []
feature_cnt = 0
for line in range(2):
    for station in range(6):
        features.append(f"L{line}_S{station}_F{feature_cnt}")
        feature_cnt += 1

matrix = rng.normal(0, 1, (1000, len(features)))
mask = rng.random(matrix.shape) < 0.8
matrix[mask] = np.nan
wide_df = pd.DataFrame(matrix, columns=features)
wide_df.insert(0, "Id", np.arange(len(wide_df)))

# (a) Unpivot it to (Id, feature, value):
sql = """
unpivot wide_df on columns(* exclude (Id)) into name feature value val
"""
df = print_execute(con, sql)
cnt_non_null = df['val'].notna().sum()
expected_non_null = wide_df.drop('Id', axis=1).notna().sum().sum()
assert cnt_non_null == expected_non_null, f"Expected {expected_non_null} non-null values, got {cnt_non_null}"

# (b) Add line and station columns parsed from feature. split_part(feature, '_', 2) gives 'S1'; regexp_extract(feature, 'L(\d+)_S(\d+)', 2)::int gives 1.
sql = """
select Id, feature, val,
       split_part(feature, '_', 1) as line,
       split_part(feature, '_', 2) as station
from (unpivot wide_df on columns(* exclude (Id)) into name feature value val) as unpvt
"""
print_execute(con, sql)
# (c) Per station, count non-missing values and distinct parts.
sql = """
with long_tab as (
    select Id, feature, val,
           split_part(feature, '_', 1) as line,
           split_part(feature, '_', 2) as station
    from (unpivot wide_df on columns(* exclude (Id)) into name feature value val) as unpvt
)
select station, count(val) as n_non_missing, count(distinct Id) as n_parts
from long_tab
group by station
"""
print_execute(con, sql)

# (d) Pivot back to one row per part with one column per station holding the count of non-missing features:
sql = """
with long_tab as (
    select Id, feature, val,
           split_part(feature, '_', 1) as line,
           split_part(feature, '_', 2) as station
    from (unpivot wide_df on columns(* exclude (Id)) into name feature value val) as unpvt
)
select * 
from (pivot long_tab on station using count(val) group by Id) as pvt
order by Id
"""
df = print_execute(con, sql)
assert len(df) == wide_df.drop('Id', axis=1).notna().any(axis=1).sum()

# Task 7
sql = """ 
select Id, list(station order by station) as path, string_agg(station::varchar, '>' order by station) as station_string
from visits group by Id

"""
print_execute(con, sql)

# Task 8
# 8. Save results
# Write the per-part path table to work/data/paths.parquet with COPY ... TO ... (FORMAT parquet) and read it back.

# Check: the round trip keeps the list type (describe shows BIGINT[] or similar, not VARCHAR).
sql = """
copy (select Id, list(station order by station) as path from visits group by Id) to 'data/paths.parquet' (format parquet)
"""
print_execute(con, sql)
sql = """
describe select * from read_parquet('data/paths.parquet')
"""
print_execute(con, sql)

# Explain in plain English
# Why is sampling rows from a long table a mistake when your model works per part?
## -> because the samples for each part might be incomplete, leading to biased or incorrect model training. Each part may have multiple rows, and sampling could exclude important information for certain parts.

# Why did a numeric column come back as text in task 5, and what is the safe default when you read a CSV whose columns you already know?
## -> Because too many missing values can cause the CSV reader to infer the column type as text. The safe default is to explicitly specify the column types when reading the CSV, especially for numeric columns.

# Why does unpivot make "count non-missing per station" an easy group-by?
## -> Unpivot transforms the wide table into a long format, where each row corresponds to a single feature value for a part. This makes it straightforward to group by station and count non-missing values, as each feature value is now in its own row, allowing for simple aggregation functions like COUNT to be applied directly.