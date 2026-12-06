from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    average_precision_score, brier_score_loss, confusion_matrix,
    precision_recall_curve, roc_auc_score, roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw" / "default_of_credit_card_clients.xls"
OUT = ROOT / "outputs"
FIG = ROOT / "reports" / "figures"
RANDOM_STATE = 42

# Expected-loss assumptions (scenario, NTD '000s per account)
# Approve if E[profit] > E[loss] => (1-PD)*margin*EAD > PD*LGD*EAD => PD < margin/(margin+LGD)
LGD = 0.60          # loss given default
MARGIN = 0.18       # net margin/profit on a good account over the horizon (as share of EAD)
# implied break-even PD threshold = MARGIN/(MARGIN+LGD)
COST_REVIEW = 0.0   # optional friction; set 0 for clean expected-loss threshold



def load_data() -> pd.DataFrame:
    df = pd.read_excel(RAW, header=1)
    df.columns = [c.strip() for c in df.columns]
    df = df.rename(columns={"default payment next month": "default"})
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


def feature_engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    bill = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay = [f"PAY_AMT{i}" for i in range(1, 7)]
    status = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
    lim = out["LIMIT_BAL"].replace(0, np.nan)
    out["utilization_1"] = out["BILL_AMT1"] / lim
    out["avg_utilization"] = out[bill].mean(axis=1) / lim
    out["pay_to_bill_ratio_1"] = out["PAY_AMT1"] / out["BILL_AMT1"].replace(0, np.nan)
    out["avg_pay_amt"] = out[pay].mean(axis=1)
    out["avg_bill_amt"] = out[bill].mean(axis=1)
    out["bill_trend"] = (out["BILL_AMT1"] - out["BILL_AMT6"]) / lim
    out["pay_trend"] = (out["PAY_AMT1"] - out["PAY_AMT6"]) / lim
    out["max_delinquency"] = out[status].max(axis=1)
    out["months_delinquent"] = (out[status] > 0).sum(axis=1)
    out["recent_delinquent"] = (out["PAY_0"] > 0).astype(int)
    out["pay_status_mean"] = out[status].mean(axis=1)
    out["credit_headroom"] = (out["LIMIT_BAL"] - out["BILL_AMT1"]) / lim
    return out.replace([np.inf, -np.inf], np.nan)


def build_feature_sets(df: pd.DataFrame):
    y = df["default"].astype(int)
    cat_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    feature_cols = [c for c in df.columns if c not in ["ID", "default"]]
    num_cols = [c for c in feature_cols if c not in cat_cols]
    X = df[feature_cols].copy()
    for c in cat_cols:
        X[c] = X[c].astype(str)
    return X, y, cat_cols, num_cols


def simple_credit_rule(df: pd.DataFrame) -> np.ndarray:
    util = (df["BILL_AMT1"] / df["LIMIT_BAL"].replace(0, np.nan)).fillna(0)
    score = (
        (df["PAY_0"] >= 1).astype(float) * 0.5
        + (df["max_delinquency"] >= 2).astype(float) * 0.3
        + (util > 0.9).astype(float) * 0.2
    )
    return score.clip(0, 1).values


def make_models(cat_cols, num_cols):
    pre_lr = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num_cols),
    ])
    pre_tree = ColumnTransformer([
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), cat_cols),
        ("num", SimpleImputer(strategy="median"), num_cols),
    ])
    lr = Pipeline([
        ("pre", pre_lr),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE)),
    ])
    lgbm = Pipeline([
        ("pre", pre_tree),
        ("clf", LGBMClassifier(
            n_estimators=400, learning_rate=0.05, num_leaves=31,
            subsample=0.8, colsample_bytree=0.8, min_child_samples=50,
            class_weight="balanced", random_state=RANDOM_STATE, verbose=-1,
        )),
    ])
    return {"Logistic Regression": lr, "LightGBM": lgbm}


def evaluate(name, prob, y_test):
    return {
        "name": name,
        "roc_auc": float(roc_auc_score(y_test, prob)),
        "pr_auc": float(average_precision_score(y_test, prob)),
        "brier": float(brier_score_loss(y_test, prob)),
        "prob": prob,
    }


def plot_roc_pr(results, y_test):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for r in results:
        fpr, tpr, _ = roc_curve(y_test, r["prob"])
        axes[0].plot(fpr, tpr, label=f"{r['name']} (AUC={r['roc_auc']:.3f})")
        prec, rec, _ = precision_recall_curve(y_test, r["prob"])
        axes[1].plot(rec, prec, label=f"{r['name']} (AP={r['pr_auc']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", lw=1)
    axes[0].set_title("ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    base = float(y_test.mean())
    axes[1].hlines(base, 0, 1, colors="k", linestyles="--", lw=1, label=f"Base rate ({base:.2f})")
    axes[1].set_title("Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "roc_pr_curves.png", dpi=160)
    plt.close(fig)


def decile_lift(y_true, prob):
    d = pd.DataFrame({"y": np.asarray(y_true), "prob": prob})
    d["decile"] = pd.qcut(d["prob"], 10, labels=False, duplicates="drop")
    d["decile"] = d["decile"].max() - d["decile"] + 1
    base = d["y"].mean()
    out = d.groupby("decile").agg(
        applicants=("y", "count"), avg_pd=("prob", "mean"),
        actual_default_rate=("y", "mean"), defaults=("y", "sum"),
    ).reset_index()
    out["lift"] = out["actual_default_rate"] / base
    out["cum_defaults"] = out["defaults"].cumsum()
    out["cum_default_capture"] = out["cum_defaults"] / out["defaults"].sum()
    out["cum_applicants_pct"] = out["applicants"].cumsum() / out["applicants"].sum()
    return out.sort_values("decile")


def plot_deciles(deciles_model, deciles_rule):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(deciles_model["decile"], deciles_model["actual_default_rate"], marker="o", label="LightGBM")
    ax.plot(deciles_rule["decile"], deciles_rule["actual_default_rate"], marker="s", label="Simple credit rule")
    ax.axhline(float(deciles_model["actual_default_rate"].mean()), color="k", ls="--", lw=1, label="Portfolio avg")
    ax.set_title("Default Rate by Risk Decile (1 = highest risk)")
    ax.set_xlabel("Decile")
    ax.set_ylabel("Actual default rate")
    ax.set_xticks(range(1, 11))
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "decile_lift.png", dpi=160)
    plt.close(fig)


def expected_loss_table(y_true, prob, ead_k):
    # approve if (1-PD)*MARGIN*EAD > PD*LGD*EAD => PD < MARGIN/(MARGIN+LGD)
    thresholds = np.arange(0.01, 0.96, 0.01)
    rows = []
    y_true = np.asarray(y_true)
    for t in thresholds:
        pred = (prob >= t).astype(int)  # 1 = decline/review
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        missed = (y_true == 1) & (pred == 0)
        good_declined = (y_true == 0) & (pred == 1)
        good_approved = (y_true == 0) & (pred == 0)
        bad_approved = (y_true == 1) & (pred == 0)
        bad_declined = (y_true == 1) & (pred == 1)
        loss_bad_approved = float((ead_k[bad_approved] * LGD).sum())
        profit_good_approved = float((ead_k[good_approved] * MARGIN).sum())
        profit_forgone = float((ead_k[good_declined] * MARGIN).sum())
        # objective: minimize (loss on bad approved + profit forgone on good declined) - review cost
        total = loss_bad_approved + profit_forgone + float(pred.sum() * COST_REVIEW)
        rows.append({
            "threshold": round(float(t), 3), "tp": int(tp), "fp": int(fp), "tn": int(tn), "fn": int(fn),
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "flagged_rate": float(pred.mean()),
            "loss_bad_approved_k": loss_bad_approved,
            "profit_forgone_k": profit_forgone,
            "profit_good_approved_k": profit_good_approved,
            "total_expected_cost_k": total,
        })
    return pd.DataFrame(rows)


def plot_threshold(cost_df):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    ax.plot(cost_df["threshold"], cost_df["total_expected_cost_k"], label="Total cost (loss + forgone profit)", color="#c0392b")
    ax.plot(cost_df["threshold"], cost_df["loss_bad_approved_k"], label="Loss on bad approved (LGD*EAD)", alpha=0.8)
    ax.plot(cost_df["threshold"], cost_df["profit_forgone_k"], label="Profit forgone on good declined (margin*EAD)", alpha=0.8)
    best = cost_df.loc[cost_df["total_expected_cost_k"].idxmin()]
    be = MARGIN / (MARGIN + LGD)
    ax.axvline(best["threshold"], color="black", ls="--", lw=1, label=f"Min-cost threshold={best['threshold']:.2f}")
    ax.axvline(be, color="gray", ls=":", lw=1, label=f"Break-even PD={be:.2f}")
    ax.set_title("Expected Loss vs Decision Threshold")
    ax.set_xlabel("PD threshold (decline/review if PD >= t)")
    ax.set_ylabel("Cost (NTD '000, test set)")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG / "threshold_cost.png", dpi=160)
    plt.close(fig)


def plot_feature_importance(model, cat_cols, num_cols):
    pre = model.named_steps["pre"]
    cat_names = list(pre.named_transformers_["cat"].get_feature_names_out(cat_cols))
    names = cat_names + num_cols
    imp = model.named_steps["clf"].feature_importances_
    imp_df = pd.DataFrame({"feature": names, "importance": imp}).sort_values("importance", ascending=True).tail(15)
    fig, ax = plt.subplots(figsize=(7.5, 5))
    ax.barh(imp_df["feature"], imp_df["importance"], color="#2a6f97")
    ax.set_title("Top Drivers - LightGBM")
    ax.set_xlabel("Feature importance (split gain)")
    fig.tight_layout()
    fig.savefig(FIG / "feature_importance_lgbm.png", dpi=160)
    plt.close(fig)
    return imp_df.sort_values("importance", ascending=False)


def main():
    for d in [OUT, FIG]:
        d.mkdir(parents=True, exist_ok=True)

    df = feature_engineer(load_data())
    X, y, cat_cols, num_cols = build_feature_sets(df)

    # Stratified random split. No application/outcome timestamp exists in this source,
    # so a true out-of-time / vintage split is not possible (noted in README).
    X_train, X_test, y_train, y_test, idx_train, idx_test = train_test_split(
        X, y, df.index, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    ead_k = (df.loc[idx_test, "BILL_AMT1"].clip(lower=0).fillna(0).values / 1000.0)
    df_test = df.loc[idx_test]

    rule_prob = simple_credit_rule(df_test)

    models = make_models(cat_cols, num_cols)
    results = []
    fitted = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        prob = model.predict_proba(X_test)[:, 1]
        results.append(evaluate(name, prob, y_test))
        fitted[name] = (model, prob)
    results.append(evaluate("Simple credit rule (PAY_0/utilization)", rule_prob, y_test))

    results_sorted = sorted(results, key=lambda r: r["pr_auc"], reverse=True)
    plot_roc_pr(results_sorted, y_test)

    best_name = "LightGBM"
    best_prob = fitted[best_name][1]

    dec_lgbm = decile_lift(y_test, best_prob)
    dec_rule = decile_lift(y_test, rule_prob)
    dec_lgbm.to_csv(OUT / "decile_lift_lgbm.csv", index=False)
    dec_rule.to_csv(OUT / "decile_lift_rule.csv", index=False)
    plot_deciles(dec_lgbm, dec_rule)

    cost_df = expected_loss_table(y_test.values, best_prob, ead_k)
    cost_df.to_csv(OUT / "threshold_expected_loss.csv", index=False)
    plot_threshold(cost_df)
    be = round(MARGIN / (MARGIN + LGD), 2)
    row_be = cost_df.iloc[(cost_df['threshold'] - be).abs().argsort()[:1]].to_dict(orient='records')[0]
    row_min = cost_df.loc[cost_df["total_expected_cost_k"].idxmin()].to_dict()
    # recommend min-cost threshold (justified by expected loss); report break-even as reference
    best_row = row_min
    best_row['breakeven_threshold'] = float(row_be['threshold'])
    best_row['breakeven_total_cost_k'] = float(row_be['total_expected_cost_k'])

    imp = plot_feature_importance(fitted[best_name][0], cat_cols, num_cols)
    imp.to_csv(OUT / "feature_importance.csv", index=False)

    metrics = []
    for r in results_sorted:
        p = r["prob"]
        tn, fp, fn, tp = confusion_matrix(y_test, (p >= 0.5).astype(int), labels=[0, 1]).ravel()
        metrics.append({
            "model": r["name"], "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "brier": r["brier"],
            "precision_at_0_5": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall_at_0_5": tp / (tp + fn) if (tp + fn) else 0.0,
        })
    pd.DataFrame(metrics).to_csv(OUT / "model_metrics.csv", index=False)

    scored = df_test[["ID", "LIMIT_BAL", "AGE", "PAY_0", "BILL_AMT1", "default"]].copy()
    scored["pd_lgbm"] = best_prob
    scored["pd_rule"] = rule_prob
    scored = scored.sort_values("pd_lgbm", ascending=False)
    scored.to_csv(OUT / "test_scored_applicants.csv", index=False)

    top = dec_lgbm[dec_lgbm["decile"] == 1].iloc[0]
    summary = {
        "rows": int(len(df)),
        "default_rate": float(y.mean()),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "best_model": best_name,
        "metrics": {r["name"]: {"roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"], "brier": r["brier"]} for r in results_sorted},
        "recommended_threshold": float(best_row["threshold"]),
        "threshold_precision": float(best_row["precision"]),
        "threshold_recall": float(best_row["recall"]),
        "threshold_flagged_rate": float(best_row["flagged_rate"]),
        "threshold_total_expected_cost_k": float(best_row["total_expected_cost_k"]),
        "threshold_loss_bad_approved_k": float(best_row["loss_bad_approved_k"]),
        "threshold_profit_forgone_k": float(best_row["profit_forgone_k"]),
        "breakeven_pd": float(MARGIN/(MARGIN+LGD)),
        "top_decile_default_rate": float(top["actual_default_rate"]),
        "top_decile_lift": float(top["lift"]),
        "top_decile_cum_default_capture": float(top["cum_default_capture"]),
        "assumptions": {
            "LGD": LGD, "MARGIN": MARGIN, "COST_REVIEW_K": COST_REVIEW,
            "breakeven_pd": MARGIN/(MARGIN+LGD),
            "ead_proxy": "BILL_AMT1 (current bill, k NTD, capped >=0)",
            "note": "Scenario assumptions for expected-loss framing, not accounting actuals.",
        },
        "watchouts": [
            "No vintage/time column in source -> true out-of-time split not possible; stratified random split used.",
            "No rejected-applicant data -> reject inference not observable; model trained on accepted/performed book only.",
            "PDs are ranking scores; calibrate before production/capital use.",
        ],
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({
        "lgbm_pr_auc": round(summary["metrics"]["LightGBM"]["pr_auc"], 4),
        "rule_pr_auc": round(summary["metrics"]["Simple credit rule (PAY_0/utilization)"]["pr_auc"], 4),
        "lr_pr_auc": round(summary["metrics"]["Logistic Regression"]["pr_auc"], 4),
        "lgbm_roc_auc": round(summary["metrics"]["LightGBM"]["roc_auc"], 4),
        "threshold": summary["recommended_threshold"],
        "recall": round(summary["threshold_recall"], 4),
        "precision": round(summary["threshold_precision"], 4),
        "top_decile_lift": round(summary["top_decile_lift"], 3),
        "top_decile_capture": round(summary["top_decile_cum_default_capture"], 3),
    }, indent=2))


if __name__ == "__main__":
    main()
