"""Part B, Tasks 1-2: create data/care.db from schema.sql, load the clean files, prove the constraints work."""
import os
import sqlite3

import pandas as pd

DB = "data/care.db"


def connect():
    con = sqlite3.connect(DB)
    con.execute("PRAGMA foreign_keys = ON")          # on every connection we open
    return con


def py(df):
    """DataFrame -> list of tuples of plain Python values, NaN -> None."""
    df = df.astype(object).where(df.notna(), None)
    return [tuple(r) for r in df.itertuples(index=False, name=None)]


def insert(con, table, df):
    marks = ",".join("?" * len(df.columns))
    con.executemany("INSERT INTO %s (%s) VALUES (%s)" % (table, ",".join(df.columns), marks), py(df))


def load(con):
    insert(con, "plans", pd.read_csv("data/plans.csv"))
    insert(con, "agents", pd.read_csv("data/agents.csv"))
    subs = pd.read_csv("data/clean/subscribers.csv", keep_default_na=False, dtype={"phone": str})
    subs["autopay"] = (subs["autopay"] == "Yes").astype(int)
    for c in ["signup_date", "cancellation_reason"]:
        subs[c] = subs[c].replace("", None)
    subs = subs.drop(columns=[c for c in subs.columns if c.endswith("_imputed") or c in ("billing_mismatch", "signup_date_invalid")])
    insert(con, "subscribers", subs)
    tickets = pd.read_csv("data/clean/tickets.csv")
    insert(con, "tickets", tickets)
    insert(con, "monthly_usage", pd.read_csv("data/clean/monthly_usage.csv"))
    con.commit()


NEW_SUB = ("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
           "monthly_charges_inr, support_calls_30d, autopay, retention_offer_declined, churned) "
           "VALUES (%s)")


def sub_values(sid="S9001", name="'Test User'", phone="'9000000001'", plan="'P01'"):
    return "'%s', %s, %s, 'Delhi', %s, 'one-year', 12, 299, 0, 1, 0, 0" % (sid, name, phone, plan)


def constraint_tests(con):
    existing_phone = con.execute("SELECT phone FROM subscribers LIMIT 1").fetchone()[0]
    attempts = [
        ("fk_unknown_plan", NEW_SUB % sub_values(plan="'P99'")),
        ("pk_duplicate", NEW_SUB % sub_values(sid="S0001")),
        ("unique_phone", NEW_SUB % sub_values(phone="'%s'" % existing_phone)),
        ("not_null_name", NEW_SUB % sub_values(name="NULL")),
        ("fk_unknown_subscriber", "INSERT INTO tickets (ticket_id, subscriber_id, created_at, category, channel, priority, "
                                  "city, agent_id, resolution_hours, text) VALUES ('T9999', 'S9999', '2026-08-02T10:00:00', "
                                  "'billing', 'app', 'Low', 'Delhi', 'A01', 1.0, 'x')"),
    ]
    rows = []
    for name, sql in attempts:
        try:
            con.execute(sql)
            rows.append((name, False, ""))
        except sqlite3.IntegrityError as e:
            rows.append((name, True, str(e)))
        con.rollback()
    con.execute(NEW_SUB % sub_values(sid="S9002", phone="'9000000002'"))
    con.execute("INSERT INTO subscribers (subscriber_id, name, phone, city, plan_id, contract, tenure_months, "
                "monthly_charges_inr, autopay, retention_offer_declined, churned) "
                "VALUES ('S9003', 'Default Test', '9000000003', 'Delhi', 'P01', 'one-year', 12, 299, 1, 0, 0)")
    country, calls = con.execute("SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id = 'S9003'").fetchone()
    rows.append(("defaults", False, "country=%s;support_calls_30d=%s" % (country, calls)))
    con.rollback()
    pd.DataFrame(rows, columns=["test", "raised", "message"]).to_csv("outputs/constraint_tests.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB):
        os.remove(DB)
    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())
    con.execute("PRAGMA foreign_keys = ON")
    load(con)
    constraint_tests(con)
    counts = [(t, con.execute("SELECT COUNT(*) FROM %s" % t).fetchone()[0])
              for t in ["plans", "subscribers", "agents", "tickets", "monthly_usage"]]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)
    print(counts)
    con.close()


if __name__ == "__main__":
    main()
