"""E5: urgency-only versus risk-aware priority queue. Run after Part D and E1:  python part_e_queue.py"""
import json

import pandas as pd

URG = {"urgent": 0, "normal": 1, "low": 2}
BAND = {"High": 0, "Medium": 1, "Low": 2}
N = 25


def main():
    ext = pd.read_csv("outputs/extraction_results.csv")
    ext = ext[ext["status"] == "accepted"]
    tk = pd.read_csv("data/clean/tickets.csv")[["ticket_id", "subscriber_id", "created_at"]]
    sc = pd.read_csv("outputs/churn_scores.csv")
    feat = pd.read_csv("outputs/subscriber_features.csv")[["subscriber_id", "churned"]]
    d = ext.merge(tk, on="ticket_id").merge(sc, on="subscriber_id").merge(feat, on="subscriber_id")
    rows = d.to_dict("records")
    urgency_only = sorted(rows, key=lambda r: (URG[r["urgency"]], r["created_at"], r["ticket_id"]))[:N]
    risk_aware = sorted(rows, key=lambda r: (URG[r["urgency"]], BAND[r["risk_band"]], r["created_at"], r["ticket_id"]))[:N]

    def churn_rate(queue):
        subs = {r["subscriber_id"]: r["churned"] for r in queue}
        return len(subs), sum(subs.values()) / len(subs)

    base = feat["churned"].mean()
    nu, ru = churn_rate(urgency_only)
    na, ra = churn_rate(risk_aware)
    out = {"base_churn_rate": round(base, 4), "urgency_only_distinct_subscribers": nu, "urgency_only_churn_rate": round(ru, 4),
           "risk_aware_distinct_subscribers": na, "risk_aware_churn_rate": round(ra, 4),
           "risk_aware_lift": round(ra / base, 2),
           "urgency_only_low_band_tickets": sum(r["risk_band"] == "Low" for r in urgency_only)}
    json.dump(out, open("outputs/queue_evaluation.json", "w"), indent=2)
    pd.DataFrame(risk_aware)[["ticket_id", "subscriber_id", "urgency", "issue_type", "risk_band", "churn_probability"]] \
        .to_csv("outputs/priority_queue.csv", index=False)
    print(out); print(pd.read_csv("outputs/priority_queue.csv").head(3))


if __name__ == "__main__":
    main()
