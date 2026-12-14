"""Part D: churn model, leakage check, imbalance handling, money-based threshold and out-of-fold scores.
Run after Part B:  python part_d_model.py     (every random choice uses seed 42)"""
import json
import os

import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

SEED = 42
NUMERIC = ["tenure_months", "monthly_charges_inr", "support_calls_30d", "autopay", "tickets_90d", "avg_resolution_hours",
           "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb"]
CATEGORICAL = ["line", "contract"]
CONTACT_COST, RETAIN_RATE, VALUE = 500, 0.35, 4800


def pipe(model):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), model)


def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)


def cv():
    return StratifiedKFold(5, shuffle=True, random_state=SEED)


def load():
    df = pd.read_csv("outputs/subscriber_features.csv")          # file order = subscriber_id order, never shuffled
    df[["tickets_90d", "high_priority_tickets"]] = df[["tickets_90d", "high_priority_tickets"]].fillna(0)
    X = pd.get_dummies(df[NUMERIC + CATEGORICAL], columns=CATEGORICAL, drop_first=True).astype(float)
    return df, X, df["churned"]


def metrics(y, pred, proba):
    return {"accuracy": accuracy_score(y, pred), "precision": precision_score(y, pred, zero_division=0),
            "recall": recall_score(y, pred, zero_division=0), "f1": f1_score(y, pred, zero_division=0),
            "roc_auc": roc_auc_score(y, proba)}


def net_value(tp, fp, cost=CONTACT_COST):
    return tp * RETAIN_RATE * VALUE - (tp + fp) * cost


def main():
    os.makedirs("outputs", exist_ok=True)
    df, X, y = load()
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    base = {"train_rows": len(Xtr), "test_rows": len(Xte), "train_churners": int(ytr.sum()), "test_churners": int(yte.sum()),
            "lazy_accuracy": round(accuracy_score(yte, np.zeros(len(yte))), 4),
            "lazy_recall": float(recall_score(yte, np.zeros(len(yte)), zero_division=0))}

    # ---- Task 2: leakage scan ----------------------------------------------------------------------------------
    scan_cols = {c: df[c] for c in NUMERIC}
    scan_cols["retention_offer_declined"] = df["retention_offer_declined"]
    scan_cols["cancellation_reason"] = df["cancellation_reason"].notna().astype(int)
    rows = []
    for name, col in scan_cols.items():
        col = col.fillna(col.median())
        a = roc_auc_score(y, col)
        auc = max(a, 1 - a)
        rows.append({"feature": name, "single_feature_auc": round(auc, 4), "flagged": bool(auc >= 0.90)})
    pd.DataFrame(rows).to_csv("outputs/leakage_scan.csv", index=False)

    leak = pd.DataFrame({"retention_offer_declined": df["retention_offer_declined"].astype(float),
                         "cancellation_reason": df["cancellation_reason"].notna().astype(float)})
    comp = []
    for variant, Xv in [("clean", X), ("with_leaks", pd.concat([X, leak], axis=1))]:
        m = pipe(lr()).fit(Xv.loc[Xtr.index], ytr)
        coefs = np.abs(m[-1].coef_[0])
        order = np.argsort(coefs)
        comp.append({"variant": variant, "test_auc": roc_auc_score(yte, m.predict_proba(Xv.loc[Xte.index])[:, 1]),
                     "largest_abs_coefficient": coefs[order[-1]],
                     "median_abs_other_coefficients": float(np.median(coefs[order[:-1]]))})
    pd.DataFrame(comp).round(4).to_csv("outputs/leakage_model_comparison.csv", index=False)

    # ---- Task 3: sixteen models by cross-validation ---------------------------------------------------------------
    models = {"lr": lr()}
    for k in (3, 5, 7, 9, 11):
        models["knn_k%d" % k] = KNeighborsClassifier(n_neighbors=k)
    models["knn_k7_manhattan"] = KNeighborsClassifier(n_neighbors=7, p=1)
    models["dt_entropy"] = DecisionTreeClassifier(criterion="entropy", random_state=SEED)
    models["dt_gini"] = DecisionTreeClassifier(criterion="gini", random_state=SEED)
    models["dt_entropy_d4"] = DecisionTreeClassifier(criterion="entropy", max_depth=4, random_state=SEED)
    for n in (10, 20, 50, 100):
        models["rf_%d" % n] = RandomForestClassifier(n_estimators=n, random_state=SEED)
    for r in (0.1, 0.5):
        models["gb_lr%s" % r] = GradientBoostingClassifier(learning_rate=r, max_depth=3, n_estimators=100, random_state=SEED)
    out = []
    for name, model in models.items():
        r = cross_validate(pipe(model), Xtr, ytr, cv=cv(), scoring={"f1": "f1", "auc": "roc_auc", "acc": "accuracy"},
                           return_train_score=True)
        auc_m, auc_s = r["test_auc"].mean(), r["test_auc"].std(ddof=1)
        out.append({"model": name, "cv_f1_mean": r["test_f1"].mean(), "cv_f1_std": r["test_f1"].std(ddof=1),
                    "cv_auc_mean": auc_m, "cv_auc_std": auc_s, "cv_auc_low": auc_m - 2 * auc_s, "cv_auc_high": auc_m + 2 * auc_s,
                    "cv_accuracy_mean": r["test_acc"].mean(), "train_accuracy_mean": r["train_acc"].mean(),
                    "fit_seconds_mean": r["fit_time"].mean()})
    pd.DataFrame(out).round(4).to_csv("outputs/model_comparison.csv", index=False)

    # ---- Task 4: three ways to handle the imbalance ----------------------------------------------------------------
    imp, sc = SimpleImputer(strategy="median").fit(Xtr), None
    Ztr_raw = imp.transform(Xtr)
    sc = StandardScaler().fit(Ztr_raw)
    Ztr, Zte = sc.transform(Ztr_raw), sc.transform(imp.transform(Xte))
    Zs, ys = SMOTE(random_state=SEED).fit_resample(Ztr, ytr)           # training rows only
    base["smote_train_rows"], base["smote_train_churners"] = int(len(ys)), int(np.sum(ys))
    variants = {"none": (LogisticRegression(max_iter=1000, random_state=SEED), Ztr, ytr),
                "class_weight_balanced": (LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"), Ztr, ytr),
                "smote": (LogisticRegression(max_iter=1000, random_state=SEED), Zs, ys)}
    imb = []
    for name, (m, A, b) in variants.items():
        m.fit(A, b)
        imb.append({"strategy": name, **metrics(yte, m.predict(Zte), m.predict_proba(Zte)[:, 1])})
    pd.DataFrame(imb).round(4).to_csv("outputs/imbalance_comparison.csv", index=False)
    json.dump(base, open("outputs/split_and_baseline.json", "w"), indent=2)

    # ---- Task 5: threshold by money -------------------------------------------------------------------------------
    plain = pipe(lr()).fit(Xtr, ytr)
    p = plain.predict_proba(Xte)[:, 1]
    yt = yte.to_numpy()
    table = []
    for thr in np.round(np.arange(0.10, 0.7001, 0.05), 2):
        pred = p >= thr
        tp, fp, fn = int((pred & (yt == 1)).sum()), int((pred & (yt == 0)).sum()), int((~pred & (yt == 1)).sum())
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        table.append({"threshold": float(thr), "tp": tp, "fp": fp, "fn": fn, "precision": prec, "recall": rec, "f1": f1,
                      "net_value_inr": net_value(tp, fp)})
    tt = pd.DataFrame(table)
    tt.round(4).to_csv("outputs/threshold_table.csv", index=False)
    best = tt.loc[tt["net_value_inr"].idxmax()]
    f1_rounded = tt["f1"].round(3)                                     # ties compared at 3 decimals, lower threshold wins
    f1_best = tt.loc[f1_rounded.idxmax()]
    dbl = tt.assign(net=[net_value(r.tp, r.fp, 1000) for r in tt.itertuples()])
    dbl_best = dbl.loc[dbl["net"].idxmax()]
    chosen = {"threshold": float(best["threshold"]), "net_value_inr": float(best["net_value_inr"]),
              "f1_optimal_threshold": float(f1_best["threshold"]), "net_value_at_f1_optimal_inr": float(f1_best["net_value_inr"]),
              "contact_cost_1000_best_threshold": float(dbl_best["threshold"]),
              "contact_cost_1000_net_value_inr": float(dbl_best["net"])}
    json.dump(chosen, open("outputs/chosen_threshold.json", "w"), indent=2)

    # ---- Task 6: coefficients and out-of-fold scores --------------------------------------------------------------
    pd.DataFrame({"feature": X.columns, "coefficient": plain[-1].coef_[0]}).round(4).to_csv("outputs/lr_coefficients.csv", index=False)
    oof = cross_val_predict(pipe(lr()), X, y, cv=cv(), method="predict_proba")[:, 1]
    T = chosen["threshold"]
    band = np.where(oof >= T, "High", np.where(oof >= T / 2, "Medium", "Low"))
    pd.DataFrame({"subscriber_id": df["subscriber_id"], "churn_probability": np.round(oof, 4), "risk_band": band}) \
        .to_csv("outputs/churn_scores.csv", index=False)
    b = pd.Series(band)
    summary = {"oof_roc_auc": round(float(roc_auc_score(y, oof)), 4), "threshold": T,
               "rows_per_band": {k: int((b == k).sum()) for k in ("High", "Medium", "Low")},
               "churn_rate_per_band": {k: round(float(y.to_numpy()[(b == k).to_numpy()].mean()), 4) for k in ("High", "Medium", "Low")}}
    json.dump(summary, open("outputs/churn_scores_summary.json", "w"), indent=2)
    print(json.dumps(base), json.dumps(chosen), json.dumps(summary), sep="\n")


if __name__ == "__main__":
    main()
