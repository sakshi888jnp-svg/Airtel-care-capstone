"""Part A, Task 4: validate records against a schema (no normalisation) and write outputs/validation_report.csv."""
import os
from collections import Counter

import pandas as pd

SCHEMA = {
    "subscriber_id": {"type": "str", "required": True},
    "plan_id": {"type": "str", "required": True, "allowed": ["P01", "P02", "P03", "P04", "P05", "P06", "P07", "P08"]},
    "contract": {"type": "str", "required": True, "allowed": ["month-to-month", "one-year", "two-year"]},
    "tenure_months": {"type": "int", "required": True, "min": 1, "max": 72},
    "monthly_charges_inr": {"type": "float", "required": True, "min": 1, "max": 3000},
    "support_calls_30d": {"type": "int", "required": True, "min": 0, "max": 20},
    "autopay": {"type": "str", "required": True, "allowed": ["Yes", "No"]},
}

MISSING = {"", "NA", "null", "None"}


def is_missing(value):
    return value is None or (isinstance(value, float) and value != value) or str(value).strip() in MISSING


def safe_int(value):
    try:
        return int(str(value).strip())
    except (ValueError, TypeError):
        return None


def safe_float(value):
    try:
        return float(str(value).strip())
    except (ValueError, TypeError):
        return None


def validate_record(record, schema):
    """Return a list of (field, rule) pairs. Nothing is repaired: 'One-Year' is a violation."""
    problems = []
    for field, rules in schema.items():
        value = record.get(field)
        if is_missing(value):
            if rules.get("required"):
                problems.append((field, "required"))
            continue
        if rules["type"] == "int":
            num = safe_int(value)
        elif rules["type"] == "float":
            num = safe_float(value)
        else:
            num = str(value)
        if num is None:
            problems.append((field, "type"))
            continue
        if "min" in rules and num < rules["min"]:
            problems.append((field, "min"))
        if "max" in rules and num > rules["max"]:
            problems.append((field, "max"))
        if "allowed" in rules and num not in rules["allowed"]:
            problems.append((field, "allowed"))
    return problems


def run_stage(stage, df):
    counts, bad_rows = Counter(), 0
    for rec in df.to_dict("records"):
        problems = validate_record(rec, SCHEMA)
        bad_rows += bool(problems)
        counts.update(problems)
    rows = [{"stage": stage, "field": f, "rule": r, "violations": n} for (f, r), n in sorted(counts.items())]
    rows.append({"stage": stage, "field": "ALL", "rule": "rows_with_any_violation", "violations": bad_rows})
    return rows


def main():
    raw = pd.read_csv("data/raw_subscribers.csv", dtype=str, keep_default_na=False)
    clean = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    rows = run_stage("raw", raw) + run_stage("clean", clean)
    os.makedirs("outputs", exist_ok=True)
    out = pd.DataFrame(rows, columns=["stage", "field", "rule", "violations"])
    out.to_csv("outputs/validation_report.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()
