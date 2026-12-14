"""Part B, Task 4: recompute q02, q03, q05, q07, q08 in pandas (and q07 in DuckDB) and compare with the SQLite results.

Why a difference of exactly 0.01 can appear: SQLite's ROUND(x, 2) rounds an exact half away from zero, while pandas
rounds an exact half to the even digit, so the two engines can differ by 0.01 on such a value (q08, S1861: SQLite -15.63,
pandas -15.62). The comparison is therefore abs(a - b) <= 0.01 + 1e-9: a literal <= 0.01 fails on floating-point error
(abs(-15.63 - -15.62) is 0.010000000000001563).
"""
import re
import sqlite3
import time

import duckdb
import numpy as np
import pandas as pd

TOL = 0.01 + 1e-9


def load_tables():
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    t = {n: pd.read_sql_query("SELECT * FROM %s" % n, con) for n in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]}
    return con, t


def sql_result(name):
    return pd.read_csv("outputs/sql_%s.csv" % name)


def same(a, b, keys):
    """True when two frames hold the same rows; numeric cells within TOL, text cells equal."""
    if list(a.columns) != list(b.columns) or len(a) != len(b):
        return False
    a = a.sort_values(keys).reset_index(drop=True)
    b = b.sort_values(keys).reset_index(drop=True)
    for c in a.columns:
        if pd.api.types.is_numeric_dtype(a[c]) and pd.api.types.is_numeric_dtype(b[c]):
            if not np.isclose(a[c].astype(float), b[c].astype(float), atol=TOL, rtol=0, equal_nan=True).all():
                return False
        elif not (a[c].astype(str) == b[c].astype(str)).all():
            return False
    return True


def pandas_q02(t):
    m = t["plans"].merge(t["subscribers"], on="plan_id", how="inner")
    g = m.groupby("plan_id").agg(subscribers=("subscriber_id", "size"), avg_charges_inr=("monthly_charges_inr", "mean"),
                                 churned=("churned", "sum")).reset_index()
    g["churn_rate_pct"] = 100.0 * g["churned"] / g["subscribers"]
    return g[["plan_id", "subscribers", "avg_charges_inr", "churn_rate_pct"]].round(2)


def pandas_q03(t):
    m = t["plans"].merge(t["subscribers"][["subscriber_id", "plan_id"]], on="plan_id", how="left")
    return m.groupby(["plan_id", "plan_name"])["subscriber_id"].count().rename("subscribers").reset_index()


def pandas_q05(t):
    tk = t["tickets"]
    b = set(tk.loc[tk["category"] == "billing", "subscriber_id"])
    r = set(tk.loc[tk["category"] == "router", "subscriber_id"])
    return pd.DataFrame([{"n_union_all": len(b) + len(r), "n_union": len(b | r), "n_intersect": len(b & r),
                          "n_billing_only": len(b - r)}])


def pandas_q07(t):
    s = t["subscribers"][["city", "subscriber_id", "monthly_charges_inr"]].copy()
    s = s.sort_values(["city", "monthly_charges_inr", "subscriber_id"], ascending=[True, False, True])
    g = s.groupby("city")["monthly_charges_inr"]
    s["row_num"] = s.groupby("city").cumcount() + 1
    s["rnk"] = g.rank(method="min", ascending=False).astype(int)
    s["dense_rnk"] = g.rank(method="dense", ascending=False).astype(int)
    s["city_avg_charges_inr"] = g.transform("mean").round(2)
    return s[s["row_num"] <= 3].reset_index(drop=True)


def pandas_q08(t):
    u = t["monthly_usage"].sort_values(["subscriber_id", "month"]).copy()
    g = u.groupby("subscriber_id")["data_gb"]
    u["usage_sep_gb"] = g.shift(1)
    u["usage_3m_avg_gb"] = g.transform(lambda x: x.rolling(3, min_periods=1).mean()).round(2)
    o = u[u["month"] == "2026-10"].copy()
    o["usage_change_pct"] = (100.0 * (o["data_gb"] - o["usage_sep_gb"]) / o["usage_sep_gb"]).round(2)
    o = o.rename(columns={"data_gb": "usage_oct_gb"})
    return o[["subscriber_id", "usage_oct_gb", "usage_sep_gb", "usage_change_pct", "usage_3m_avg_gb"]].reset_index(drop=True)


def duckdb_q07(subscribers):
    return duckdb.sql("""
        WITH ranked AS (
            SELECT city, subscriber_id, monthly_charges_inr,
                   ROW_NUMBER() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC, subscriber_id) AS row_num,
                   RANK()       OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS rnk,
                   DENSE_RANK() OVER (PARTITION BY city ORDER BY monthly_charges_inr DESC) AS dense_rnk,
                   AVG(monthly_charges_inr) OVER (PARTITION BY city) AS city_avg_charges_inr
            FROM subscribers)
        SELECT city, subscriber_id, monthly_charges_inr, row_num, rnk, dense_rnk,
               ROUND(city_avg_charges_inr, 2) AS city_avg_charges_inr
        FROM ranked WHERE row_num <= 3 ORDER BY city, row_num""").df()


def duckdb_q08(monthly_usage):
    mu = monthly_usage          # DuckDB finds the DataFrame by this local name
    return duckdb.sql("""
        SELECT subscriber_id, usage_oct_gb, usage_sep_gb,
               ROUND(100.0 * (usage_oct_gb - usage_sep_gb) / usage_sep_gb, 2) AS usage_change_pct, usage_3m_avg_gb
        FROM (SELECT subscriber_id, month, data_gb AS usage_oct_gb,
                     LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS usage_sep_gb,
                     ROUND(AVG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month
                                              ROWS BETWEEN 2 PRECEDING AND CURRENT ROW), 2) AS usage_3m_avg_gb
              FROM mu) WHERE month = '2026-10' ORDER BY subscriber_id""").df()


def timed(fn, repeats=5):
    best = None
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        dt = time.perf_counter() - t0
        best = dt if best is None else min(best, dt)
    return best


def main():
    con, t = load_tables()
    subscribers = t["subscribers"]
    jobs = [("q02_plan_summary", pandas_q02(t), "pandas", ["plan_id"]),
            ("q03_plan_leftjoin", pandas_q03(t), "pandas", ["plan_id"]),
            ("q05_set_operations", pandas_q05(t), "pandas", ["n_union_all"]),
            ("q07_top_per_city", pandas_q07(t), "pandas", ["city", "row_num"]),
            ("q08_usage_trend", pandas_q08(t), "pandas", ["subscriber_id"]),
            ("q07_top_per_city", duckdb_q07(subscribers), "duckdb", ["city", "row_num"])]
    rows = []
    for name, other, engine, keys in jobs:
        sql = sql_result(name)
        rows.append({"query": name, "engine": engine, "rows_sql": len(sql), "rows_other": len(other),
                     "match": bool(same(sql, other, keys))})
    pd.DataFrame(rows).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    print(pd.DataFrame(rows))

    text = open("queries.sql", encoding="utf-8").read()
    q01 = re.split(r"^-- name: (\w+)\s*$", text, flags=re.M)
    q01_sql = dict(zip(q01[1::2], q01[2::2]))
    sql = re.sub(r"\s+LIMIT\s+\d+\s+OFFSET\s+\d+\s*;?\s*$", "", q01_sql["q01_filter"].strip(), flags=re.I)
    n = len(pd.read_sql_query(sql, con))
    with open("outputs/q01_unpaged_rows.txt", "w") as f:
        f.write("%d\n" % n)
    print("q01 unpaged rows:", n)

    q = {k: v.strip().rstrip(";") for k, v in q01_sql.items()}
    eng = []
    for name in ["q07_top_per_city", "q08_usage_trend"]:
        eng.append({"engine": "sqlite", "query": name, "seconds": timed(lambda: pd.read_sql_query(q[name], con))})
    eng.append({"engine": "pandas", "query": "q07_top_per_city", "seconds": timed(lambda: pandas_q07(t))})
    eng.append({"engine": "pandas", "query": "q08_usage_trend", "seconds": timed(lambda: pandas_q08(t))})
    eng.append({"engine": "duckdb", "query": "q07_top_per_city", "seconds": timed(lambda: duckdb_q07(subscribers))})
    eng.append({"engine": "duckdb", "query": "q08_usage_trend", "seconds": timed(lambda: duckdb_q08(t["monthly_usage"]))})
    out = pd.DataFrame(eng)
    out["seconds"] = out["seconds"].round(5)
    out.to_csv("outputs/engine_comparison.csv", index=False)
    print(out)


if __name__ == "__main__":
    main()
