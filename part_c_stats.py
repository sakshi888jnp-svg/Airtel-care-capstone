"""Part C: statistical evidence on Part A's clean tickets. Run:  python part_c_stats.py"""
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

METROS = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed():
    tickets = pd.read_csv("data/clean/tickets.csv")
    return tickets[tickets["resolution_hours"].notna()].reset_index(drop=True)


def descriptives(x):
    d = [("n", len(x)), ("mean", x.mean()), ("median", x.median()), ("std_sample", x.std(ddof=1)),
         ("std_population", x.std(ddof=0)), ("skew", x.skew()), ("q1", x.quantile(0.25)), ("q3", x.quantile(0.75))]
    pd.DataFrame(d, columns=["metric", "value"]).round(4).to_csv("outputs/descriptives.csv", index=False)


def outliers(x):
    q1, q3 = x.quantile(0.25), x.quantile(0.75)
    iqr = q3 - q1
    rows = [("IQR", k, int((x > q3 + k * iqr).sum())) for k in (1.0, 1.5, 3.0)]
    z = (x - x.mean()) / x.std(ddof=0)
    rows.append(("z-score", 3, int((z.abs() > 3).sum())))
    pd.DataFrame(rows, columns=["method", "parameter", "count"]).to_csv("outputs/outliers.csv", index=False)


def sampling(df):
    pop_mean = df["resolution_hours"].mean()
    pop_share = df["city"].value_counts(normalize=True)
    samples = {"srs": df.sample(400, random_state=7),
               "stratified": df.groupby("city", group_keys=False).sample(frac=400 / len(df), random_state=7),
               "convenience": df.sort_values(["city", "ticket_id"]).head(400)}
    rows = []
    for name, s in samples.items():
        share = s["city"].value_counts(normalize=True).reindex(pop_share.index).fillna(0)
        rows.append({"method": name, "n": len(s), "mean_error": abs(s["resolution_hours"].mean() - pop_mean),
                     "city_tvd": 0.5 * (share - pop_share).abs().sum()})
    pd.DataFrame(rows).round(4).to_csv("outputs/sampling.csv", index=False)


def clt(values):
    rng = np.random.default_rng(42)
    means = np.array([rng.choice(values, size=50, replace=True).mean() for _ in range(500)])
    pop_sd = values.std(ddof=0)
    se = pop_sd / np.sqrt(50)
    emp = means.std(ddof=1)
    out = {"empirical_sd_of_means": float(emp), "theoretical_se": float(se), "ratio": float(emp / se),
           "skew_of_means": float(pd.Series(means).skew()), "skew_of_population": float(pd.Series(values).skew())}
    json.dump({k: round(v, 4) for k, v in out.items()}, open("outputs/clt.json", "w"), indent=2)


def hypothesis_tests(df):
    x = df["resolution_hours"].to_numpy(float)
    rows = []

    def add(tid, desc, stat, dof, p):
        rows.append({"test_id": tid, "description": desc, "statistic": round(float(stat), 4), "df": dof,
                     "p_value": float(p), "decision": "reject_H0" if p < 0.05 else "fail_to_reject_H0"})

    n = len(x)                                                     # T1 one-sample, H0 mean = 24
    t1 = (x.mean() - 24) / (x.std(ddof=1) / np.sqrt(n))
    add("T1", "one-sample t: mean resolution = 24 h", t1, n - 1, 2 * stats.t.sf(abs(t1), n - 1))

    wd = pd.to_datetime(df["created_at"]).dt.dayofweek < 5          # T2 weekday vs weekend
    a, b = x[wd.to_numpy()], x[~wd.to_numpy()]
    t2 = (a.mean() - b.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    d2 = len(a) + len(b) - 2
    add("T2", "two-sample t: weekday vs weekend (Welch SE, n1+n2-2 df)", t2, d2, 2 * stats.t.sf(abs(t2), d2))

    ag = pd.read_csv("data/agents.csv")                            # T3 paired
    d = (ag["hours_before"] - ag["hours_after"]).to_numpy(float)
    t3 = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    add("T3", "paired t: agent hours before - after training", t3, len(d) - 1, 2 * stats.t.sf(abs(t3), len(d) - 1))

    m = df[df["city"].isin(METROS)]                                # T4 one-way ANOVA by hand
    groups = [m.loc[m["city"] == c, "resolution_hours"].to_numpy(float) for c in METROS]
    N, k = sum(len(g) for g in groups), len(groups)
    grand = np.concatenate(groups).mean()
    ssb = sum(len(g) * (g.mean() - grand) ** 2 for g in groups)
    ssw = sum(((g - g.mean()) ** 2).sum() for g in groups)
    F = (ssb / (k - 1)) / (ssw / (N - k))
    add("T4", "one-way ANOVA: resolution by metro city", F, k - 1, stats.f.sf(F, k - 1, N - k))

    table = pd.crosstab(m["city"], m["channel"])                   # T5 chi-square independence
    chi2, p5, dof5, _ = stats.chi2_contingency(table.to_numpy())
    add("T5", "chi-square: channel mix vs metro city", chi2, int(dof5), p5)
    pd.DataFrame(rows).to_csv("outputs/hypothesis_tests.csv", index=False)


def intervals(df):
    rows = []
    for c in METROS:
        v = df.loc[df["city"] == c, "resolution_hours"].to_numpy(float)
        h = stats.t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v))
        rows.append({"city": c, "n": len(v), "mean": v.mean(), "ci_low": v.mean() - h, "ci_high": v.mean() + h})
    pd.DataFrame(rows).round(2).to_csv("outputs/confidence_intervals.csv", index=False)


def error_rates(values):
    rows = []
    for true_mean, n in [(24, 40), (28, 40), (24, 160), (28, 160)]:
        pop = values - values.mean() + true_mean
        rng = np.random.default_rng(11)                            # fresh for each scenario
        crit = stats.t.ppf(0.975, n - 1)
        rejects = 0
        for _ in range(2000):
            s = rng.choice(pop, size=n, replace=True)
            t = (s.mean() - 24) / (s.std(ddof=1) / np.sqrt(n))
            rejects += abs(t) > crit
        rows.append({"true_mean": true_mean, "sample_size": n, "rejection_rate": rejects / 2000})
    pd.DataFrame(rows).to_csv("outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    df = load_closed()
    x = df["resolution_hours"]
    descriptives(x)
    outliers(x)
    sampling(df)
    clt(x.to_numpy(float))
    hypothesis_tests(df)
    intervals(df)
    error_rates(x.to_numpy(float))
    for f in ["descriptives", "outliers", "sampling", "hypothesis_tests", "confidence_intervals", "error_rates"]:
        print(f); print(pd.read_csv("outputs/%s.csv" % f).to_string(index=False))
    print(open("outputs/clt.json").read())


if __name__ == "__main__":
    main()
