import duckdb
import pandas as pd


def execute_sql(con, query, n_heads = 5, print_result = True):
    print(f"Executing query:\n{query}")
    result = con.execute(query).df()
    if print_result:
        print(f"Result:\n{result.head(n_heads)}\n")
        print("-" * 40)
    return result

conn = duckdb.connect()

# Set up
sql = """
create table visits as
with p as (
  select i as Id, (hash(i, 'start') % 170000) / 100.0 as t0 from range(50000) t(i)
),
v as (
  select Id, t0, s as station_idx from p, range(24) r(s) where hash(Id, s) % 10 < 4
)
select Id,
       'L' || (station_idx // 6) || '_S' || station_idx as station,
       station_idx,
       round(t0 + station_idx * 0.5 + (hash(Id, station_idx, 'd') % 100) / 100.0, 2) as ts
from v
"""
execute_sql(conn, sql, print_result = False)

sql = """
select * from visits
"""
execute_sql(conn, sql, print_result = True)

# Task 1: 
# Count pairs of rows with the same Id and the same ts.
# Check: the count is greater than zero (about 800 on the checked run).
# Why it matters: with ties, order by ts alone gives an arbitrary order between the tied rows, so row_number and lag 
# can differ between runs. Every window in this file must 
# order by ts, station_idx. The real Bosch date table has 
# many ties, because several features of one station share a timestamp.
sql = """
select Id, ts, count(*) as n_ties
from visits
group by Id, ts
having count(*) > 1
order by Id asc, ts asc
"""
print("Task 1: Count pairs of rows with the same Id and the same ts.")
df = execute_sql(conn, sql, print_result = True)
cnt = df[df['n_ties'] > 0].shape[0]
print(f"Number of pairs with the same Id and ts: {cnt}")
# Task 2:
# Per part, add:

# step: 1 for the first station visited, 2 for the next, and so on (row_number)
# dt_prev: time since the previous station (lag); NULL on the first step
# next_station: the station visited next (lead)
sql = """
select Id, station, ts,
        row_number() over w as step,
        ts - lag(ts) over w as dt_prev,
        lead(station) over w as next_station
from visits
window w as (partition by Id order by ts, station_idx)
order by Id, ts, station_idx
"""
execute_sql(conn, sql, print_result = True)
df = execute_sql(conn, "select * from visits", print_result = False)
df = df.sort_values(by=['Id', 'ts', 'station_idx']).groupby('Id').agg(
    step=('station', lambda x: pd.Series(range(1, len(x) + 1))),
    dt_prev=('ts', lambda x: x.diff()),
    next_station=('station', lambda x: x.shift(-1))
)
print(df.head(5))

# 3. First, last and time on the line, two ways
# (a) As window columns on every row: min(ts) over (partition
# by Id), max(ts) over (partition by Id), count(*) over (partition by Id).
sql = """
select Id, station, ts,
        min(ts) over w as min_ts,
        max(ts) over w as max_ts,
        count(*) over w as count
from visits
window w as (partition by Id)
"""
execute_sql(conn, sql, print_result = True)


# (b) As one row per part with group by Id, plus max(ts) - mi
# (ts) as time_on_line.
sql = """
select Id, max(ts) - min(ts) as time_on_line
from visits
group by Id
"""
execute_sql(conn, sql, print_result = True)

# (c) The first and last station per part, with arg_mi
# (station, ts) and arg_max(station, ts).
sql = """
select Id,
       arg_min(station, ts) as first_station,
       arg_max(station, ts) as last_station
from visits
group by Id
order by Id
"""
execute_sql(conn, sql, print_result = True)

# (d) The first row per part using qualify:

# select * from visits
# qualify row_number() over (partition by Id order by ts, station_idx) = 1
sql = """
select * from visits
qualify row_number() over (partition by Id order by ts, station_idx) = 1
order by Id
"""
execute_sql(conn, sql, print_result = True)

# Check: (a) and (b) agree for every part. time_on_line is
# between 0 and about 12.5. The qualify result has one row
# per part, and its station equals arg_min(station, ts) from
# (c) except possibly where the first timestamp is tied.