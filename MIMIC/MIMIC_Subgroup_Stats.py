import os
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix
import matplotlib.pyplot as plt
import statsmodels.api as sm

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ANALYSIS_CSV = os.path.join(BASE_DIR, "Logistic_Subgroup\mimic_logistic_test_analysis_df.csv")
OUT_TABLE = os.path.join(BASE_DIR, "mimic_subgroup_auc_table.csv")
OUT_INTERACTION = os.path.join(BASE_DIR, "mimic_interaction_pvalues.csv")
OUT_FIG = os.path.join(BASE_DIR, "mimic_subgroup_forest_auc.png")

SUBGROUP_COLS = [
    "age_ge_65",
    "male",
    "map_lt_65",
    "cr_ge_2",
    "glu_ge_180",
]

def bootstrap_auc_ci(y_true, y_prob, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob).astype(float)
    auc = roc_auc_score(y_true, y_prob)
    aucs = []
    n = len(y_true)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        if len(np.unique(y_true[idx])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[idx], y_prob[idx]))
    aucs = np.array(aucs)
    lo = np.percentile(aucs, 2.5)
    hi = np.percentile(aucs, 97.5)
    return auc, lo, hi

def recall_at_05(y_true, y_prob, thr=0.5):
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(y_prob) >= thr).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    recall = tp / (tp + fn) if (tp + fn) > 0 else np.nan
    return recall

def interaction_pvalue(df, subgroup_col):
    tmp = df.dropna(subset=["y", "pred_logit", subgroup_col]).copy()
    y = tmp["y"].astype(int).values
    X = pd.DataFrame({
        "pred_logit": tmp["pred_logit"].astype(float).values,
        "subgroup": tmp[subgroup_col].astype(int).values,
    })
    X["interaction"] = X["pred_logit"] * X["subgroup"]
    X = sm.add_constant(X, has_constant="add")
    model = sm.Logit(y, X).fit(disp=False)
    p_int = model.pvalues.get("interaction", np.nan)
    return float(p_int)

def subgroup_label(col, level):
    mapping = {
        "age_ge_65": {0: "Age <65", 1: "Age ≥65"},
        "male": {0: "Female", 1: "Male"},
        "map_lt_65": {0: "MAP ≥65", 1: "MAP <65"},
        "cr_ge_2": {0: "Cr <2.0", 1: "Cr ≥2.0"},
        "glu_ge_180": {0: "Glucose <180", 1: "Glucose ≥180"},
    }
    return mapping.get(col, {}).get(level, f"{col}={level}")

def main():
    df = pd.read_csv(ANALYSIS_CSV)
    print("[OK] Loaded analysis_df:", df.shape)
    overall_auc, overall_lo, overall_hi = bootstrap_auc_ci(df["y"], df["pred_prob"])
    overall_recall = recall_at_05(df["y"], df["pred_prob"])
    print(f"[Overall] AUC={overall_auc:.4f} ({overall_lo:.4f}-{overall_hi:.4f}), Recall@0.5={overall_recall:.4f}")
    rows = []
    pvals = []
    for col in SUBGROUP_COLS:
        p_int = interaction_pvalue(df, col)
        pvals.append({"subgroup": col, "p_for_interaction": p_int})
        for level in [0, 1]:
            sub = df[df[col] == level].copy()
            n = len(sub)
            e = int(sub["y"].sum())
            if n == 0 or sub["y"].nunique() < 2:
                rows.append({
                    "subgroup_var": col,
                    "level": level,
                    "label": subgroup_label(col, level),
                    "n": n,
                    "events": e,
                    "auc": np.nan,
                    "auc_lo": np.nan,
                    "auc_hi": np.nan,
                    "recall_05": np.nan,
                    "p_for_interaction": p_int,
                })
                continue
            auc, lo, hi = bootstrap_auc_ci(sub["y"], sub["pred_prob"])
            rec = recall_at_05(sub["y"], sub["pred_prob"])
            rows.append({
                "subgroup_var": col,
                "level": level,
                "label": subgroup_label(col, level),
                "n": n,
                "events": e,
                "auc": auc,
                "auc_lo": lo,
                "auc_hi": hi,
                "recall_05": rec,
                "p_for_interaction": p_int,
            })
    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_TABLE, index=False)
    p_df = pd.DataFrame(pvals).to_csv(OUT_INTERACTION, index=False)
    print("[OK] Saved table:", OUT_TABLE)
    print("[OK] Saved interaction p-values:", OUT_INTERACTION)
    plot_df = out_df.copy()
    plot_df = plot_df.sort_values(["subgroup_var", "level"], ascending=[True, True]).reset_index(drop=True)
    plot_df = plot_df.dropna(subset=["auc", "auc_lo", "auc_hi"]).copy()
    y_pos = np.arange(len(plot_df))
    aucs = plot_df["auc"].values
    xerr_low = aucs - plot_df["auc_lo"].values
    xerr_high = plot_df["auc_hi"].values - aucs
    plt.figure(figsize=(8, max(4, 0.35 * len(plot_df))))
    plt.errorbar(
        aucs,
        y_pos,
        xerr=[xerr_low, xerr_high],
        fmt="o",
        capsize=3,
    )
    plt.axvline(overall_auc, linestyle="--")
    plt.yticks(y_pos, plot_df["label"])
    plt.xlabel("AUC (95% CI)")
    plt.title("MIMIC-IV subgroup performance (Logistic)")
    plt.gca().invert_yaxis()
    plt.tight_layout()
    plt.savefig(OUT_FIG, dpi=300)
    plt.close()
    print("[OK] Saved forest plot:", OUT_FIG)

if __name__ == "__main__":
    main()