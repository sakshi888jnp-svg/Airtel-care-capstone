"""Part A: audit, clean and measure. Run after part_a_ingest.py:  python part_a_clean.py
Every step works on a copy, so the whole run is repeatable (two runs give the same SHA-256)."""
import hashlib
import json
import os
import random

import numpy as np
import pandas as pd

from mock_api import MockTicketAPI
from part_a_ingest import dedupe, fetch_all

MISSING = ["", "NA", "null", "None"]
OUT_COLS = ["subscriber_id", "name", "phone", "city", "plan_id", "contract", "tenure_months", "monthly_charges_inr",
            "support_calls_30d", "autopay", "signup_date", "cancellation_reason", "retention_offer_declined", "churned",
            "tenure_months_imputed", "monthly_charges_inr_imputed", "support_calls_30d_imputed", "billing_mismatch",
            "signup_date_invalid"]


def read_raw():
    return pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)


def is_missing(s):
    return s.str.strip().isin(MISSING)


def audit(raw, plans):
    """Task 3: 14 measured checks on the raw export, written to outputs/audit_report.csv."""
    dedup = raw.drop_duplicates()
    tenure = pd.to_numeric(raw["tenure_months"], errors="coerce")
    charges = pd.to_numeric(raw["monthly_charges_inr"], errors="coerce")
    total = pd.to_numeric(raw["total_billed_inr"], errors="coerce")
    ok = tenure.between(1, 72) & (charges > 0)
    plan = raw["plan_id"].str.strip()
    checks = [
        ("rows", len(raw)),
        ("exact_duplicate_rows", int(raw.duplicated().sum())),
        ("key_duplicate_rows_after_exact", int(dedup.duplicated("subscriber_id").sum())),
        ("missing_tenure_months", int(is_missing(raw["tenure_months"]).sum())),
        ("missing_monthly_charges_inr", int(is_missing(raw["monthly_charges_inr"]).sum())),
        ("missing_support_calls_30d", int(is_missing(raw["support_calls_30d"]).sum())),
        ("missing_plan_id", int(is_missing(raw["plan_id"]).sum())),
        ("contract_distinct_raw", int(raw["contract"].nunique())),
        ("city_distinct_raw", int(raw["city"].nunique())),
        ("tenure_out_of_range", int((tenure.notna() & ~tenure.between(1, 72)).sum())),
        ("monthly_charges_not_positive", int((charges <= 0).sum())),
        ("billing_total_mismatch", int((ok & (total != tenure * charges)).sum())),
        ("unparseable_signup_date", int(pd.to_datetime(raw["signup_date"], errors="coerce").isna().sum())),
        ("unknown_plan_id", int((~is_missing(raw["plan_id"]) & ~plan.isin(plans["plan_id"])).sum())),
    ]
    out = pd.DataFrame(checks, columns=["check", "value"])
    out.to_csv("outputs/audit_report.csv", index=False)
    return out


# ---- cleaning rules, in the order of the brief; each returns a new frame ----------------------------------------
def step1_trim(df):
    df = df.copy()
    for c in df.columns:
        df[c] = df[c].str.strip().str.replace(r"\s+", " ", regex=True)
    return df


def step2_missing(df):
    df = df.copy()
    for c in df.columns:
        if c != "cancellation_reason":
            df[c] = df[c].mask(df[c].isin(MISSING))
    return df


def step3_standardise(df):
    df = df.copy()
    df["name"] = df["name"].str.title()
    df["phone"] = df["phone"].str.replace(r"\D", "", regex=True).str[-10:]
    df["contract"] = (df["contract"].str.lower().str.replace(" ", "-", regex=False)
                      .str.replace("mnth-to-month", "month-to-month", regex=False))
    df["city"] = df["city"].str.title()
    return df


def step4_dedupe(df):
    df = df.copy()
    n0 = len(df)
    df = df.drop_duplicates()
    exact = n0 - len(df)
    df["_order"] = np.arange(len(df))
    df = df.sort_values(["last_updated", "_order"], kind="stable")
    n1 = len(df)
    df = df.drop_duplicates("subscriber_id", keep="last")
    stale = n1 - len(df)
    return df.drop(columns="_order"), exact, stale


def step5_reject_plans(df, plans):
    df = df.copy()
    miss = df["plan_id"].isna()
    unknown = ~miss & ~df["plan_id"].isin(plans["plan_id"])
    rejected = [(r, "missing_plan_id") for r in df.loc[miss, "subscriber_id"]] + \
               [(r, "unknown_plan_id") for r in df.loc[unknown, "subscriber_id"]]
    return df[~(miss | unknown)].copy(), rejected


def step6_numeric(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d", "total_billed_inr"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df.loc[~df["tenure_months"].between(1, 72), "tenure_months"] = np.nan
    df.loc[df["monthly_charges_inr"] <= 0, "monthly_charges_inr"] = np.nan
    return df


def step7_impute(df):
    df = df.copy()
    for c in ["tenure_months", "monthly_charges_inr", "support_calls_30d"]:
        df[c + "_imputed"] = df[c].isna()
    df["tenure_months"] = df["tenure_months"].fillna(df["tenure_months"].median())
    df["support_calls_30d"] = df["support_calls_30d"].fillna(df["support_calls_30d"].median())
    df["monthly_charges_inr"] = df["monthly_charges_inr"].fillna(
        df.groupby("plan_id")["monthly_charges_inr"].transform("median"))
    return df


def step8_dates(df):
    df = df.copy()
    d = pd.to_datetime(df["signup_date"], errors="coerce")
    df["signup_date_invalid"] = d.isna()
    df["signup_date"] = d.dt.strftime("%Y-%m-%d").fillna("")
    return df


def step9_billing(df):
    df = df.copy()
    evaluated = ~df["tenure_months_imputed"] & ~df["monthly_charges_inr_imputed"]
    df["billing_mismatch"] = evaluated & (df["total_billed_inr"] != df["tenure_months"] * df["monthly_charges_inr"])
    return df


def step10_finish(df):
    df = df.sort_values("subscriber_id").reset_index(drop=True)
    for c in ["tenure_months", "support_calls_30d", "retention_offer_declined", "churned"]:
        df[c] = df[c].astype(float).astype(int)
    if (df["monthly_charges_inr"] % 1 == 0).all():
        df["monthly_charges_inr"] = df["monthly_charges_inr"].astype(int)
    df["cancellation_reason"] = df["cancellation_reason"].fillna("")
    return df[OUT_COLS]


def clean_subscribers(raw, plans):
    df = step1_trim(raw)
    df = step2_missing(df)
    df = step3_standardise(df)
    df, exact, stale = step4_dedupe(df)
    df, rejected = step5_reject_plans(df, plans)
    df = step6_numeric(df)
    df = step7_impute(df)
    df = step8_dates(df)
    df = step9_billing(df)
    return step10_finish(df), exact, stale, rejected


def sha256_of(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def run_once(plans):
    """One full cleaning run of all three sources. Returns everything the log and the experiment need."""
    os.makedirs("data/clean", exist_ok=True)
    raw = read_raw()
    subs, exact, stale, rejected_subs = clean_subscribers(raw, plans)
    subs.to_csv("data/clean/subscribers.csv", index=False)
    ids = set(subs["subscriber_id"])

    rows, _ = fetch_all(MockTicketAPI(), sleep=lambda s: None)
    tickets = pd.DataFrame(dedupe(rows))
    orphan_t = tickets[~tickets["subscriber_id"].isin(ids)]
    tickets = tickets[tickets["subscriber_id"].isin(ids)].copy()
    tickets["created_at"] = pd.to_datetime(tickets["created_at"]).dt.strftime("%Y-%m-%dT%H:%M:%S")
    tickets = tickets.sort_values("ticket_id").reset_index(drop=True)
    tickets.to_csv("data/clean/tickets.csv", index=False)

    usage = pd.read_csv("data/monthly_usage.csv", dtype={"subscriber_id": str, "month": str})
    orphan_u = usage[~usage["subscriber_id"].isin(ids)]
    usage = usage[usage["subscriber_id"].isin(ids)]
    usage.to_csv("data/clean/monthly_usage.csv", index=False)

    rej = [("subscriber", r, why) for r, why in rejected_subs]
    rej += [("ticket", t, "orphan_subscriber") for t in orphan_t["ticket_id"]]
    rej += [("monthly_usage", "%s|%s" % (s, m), "orphan_subscriber") for s, m in zip(orphan_u["subscriber_id"], orphan_u["month"])]
    pd.DataFrame(rej, columns=["entity", "record_id", "reason"]).to_csv("outputs/rejected_rows.csv", index=False)
    return subs, tickets, usage, exact, stale, rejected_subs, orphan_t, orphan_u


def imputation_experiment(subs):
    """Hide 200 known charges and impute them three ways; MAE in rupees."""
    known = subs[~subs["monthly_charges_inr_imputed"]].sort_values("subscriber_id").reset_index(drop=True)
    rng = random.Random(7)
    hidden = rng.sample(range(len(known)), 200)
    mask = np.zeros(len(known), dtype=bool)
    mask[hidden] = True
    train, test = known[~mask], known[mask]
    truth = test["monthly_charges_inr"].astype(float)
    plan_med = train.groupby("plan_id")["monthly_charges_inr"].median()
    preds = {"global_mean": np.full(len(test), train["monthly_charges_inr"].mean()),
             "global_median": np.full(len(test), train["monthly_charges_inr"].median()),
             "plan_median": test["plan_id"].map(plan_med).astype(float).values}
    out = pd.DataFrame([(k, float(np.mean(np.abs(truth.values - v)))) for k, v in preds.items()],
                       columns=["strategy", "mae_inr"]).round(2)
    out.to_csv("outputs/imputation_experiment.csv", index=False)
    return out


def main():
    os.makedirs("outputs", exist_ok=True)
    plans = pd.read_csv("data/plans.csv")
    audit(read_raw(), plans)
    subs, tickets, usage, exact, stale, rejected_subs, orphan_t, orphan_u = run_once(plans)
    sha1 = sha256_of("data/clean/subscribers.csv")
    run_once(plans)                                   # second, separate full run
    sha2 = sha256_of("data/clean/subscribers.csv")
    log = {"exact_duplicates_dropped": exact, "stale_key_duplicates_dropped": stale,
           "rejected_subscribers": len(rejected_subs),
           "imputed_tenure_months": int(subs["tenure_months_imputed"].sum()),
           "imputed_monthly_charges_inr": int(subs["monthly_charges_inr_imputed"].sum()),
           "imputed_support_calls_30d": int(subs["support_calls_30d_imputed"].sum()),
           "billing_mismatch_flagged": int(subs["billing_mismatch"].sum()),
           "signup_date_invalid_flagged": int(subs["signup_date_invalid"].sum()),
           "subscribers_out": len(subs), "tickets_out": len(tickets), "usage_rows_out": len(usage),
           "rejected_tickets": len(orphan_t), "rejected_usage_rows": len(orphan_u),
           "sha256_run1": sha1, "sha256_run2": sha2}
    with open("outputs/clean_log.json", "w") as f:
        json.dump(log, f, indent=2)
    print(json.dumps(log, indent=2))
    print(imputation_experiment(subs))


if __name__ == "__main__":
    main()
