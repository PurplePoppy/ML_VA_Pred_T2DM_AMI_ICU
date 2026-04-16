import os
import numpy as np
import pandas as pd
import sqlalchemy as sa
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOGISTIC_DIR = os.path.join(BASE_DIR, "Logistic_Subgroup")
MODEL_PATH = os.path.join(LOGISTIC_DIR, "best_model_logistic.joblib")
TEST_ID_PATH = os.path.join(LOGISTIC_DIR, "mimic_test_ids_labels.csv")
OUT_ANALYSIS_CSV = os.path.join(LOGISTIC_DIR, "mimic_logistic_test_analysis_df.csv")

DB_USER = "postgres"
DB_PWD = "123456"
DB_HOST = "localhost"
DB_PORT = "5431"
DB_NAME = "mimiciv"

WIDE_TABLE = "mimiciv_derived.t2dm_ami_icustay_wide"
SUBGROUP_VIEW = "mimiciv_derived.t2dm_ami_icustay_subgroup"
TARGET_COL = "vt_vf_ca_icu"

def prob_to_logit(p: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    p = np.clip(p, eps, 1.0 - eps)
    return np.log(p / (1.0 - p))

def get_engine():
    conn_str = f"postgresql+psycopg2://{DB_USER}:{DB_PWD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    return sa.create_engine(conn_str)

def build_X_from_wide(df: pd.DataFrame) -> pd.DataFrame:
    drop_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "icu_intime",
        "icu_outtime",
        TARGET_COL
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    X = df.drop(columns=drop_cols)
    return X

def main():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"MODEL_PATH not found: {MODEL_PATH}")
    if not os.path.exists(TEST_ID_PATH):
        raise FileNotFoundError(f"TEST_ID_PATH not found: {TEST_ID_PATH}")
    print("[OK] Found model:", MODEL_PATH)
    print("[OK] Found test id file:", TEST_ID_PATH)
    model = joblib.load(MODEL_PATH)
    if not hasattr(model, "predict_proba"):
        raise TypeError("Loaded model has no predict_proba(). "
                        "Please ensure you saved the full Pipeline (preprocess + clf).")
    print("[OK] Loaded best_model (Pipeline).")
    test_id_df = pd.read_csv(TEST_ID_PATH)
    if "stay_id" not in test_id_df.columns or "y" not in test_id_df.columns:
        raise KeyError(f"{TEST_ID_PATH} must contain columns: stay_id, y")
    stay_id_test = test_id_df["stay_id"].astype(int).values
    y_test = test_id_df["y"].astype(int).values
    print("[OK] Loaded test ids/labels.")
    print("     n_test =", len(stay_id_test), " events =", int(y_test.sum()))
    engine = get_engine()
    wide_df = pd.read_sql(f"SELECT * FROM {WIDE_TABLE};", engine)
    print("[OK] Loaded wide table:", wide_df.shape)
    wide_df = wide_df.dropna(subset=[TARGET_COL]).copy()
    wide_df["stay_id"] = wide_df["stay_id"].astype(int)
    test_wide = wide_df[wide_df["stay_id"].isin(stay_id_test)].copy()
    test_wide = test_wide.set_index("stay_id").loc[stay_id_test].reset_index()
    if test_wide.shape[0] != len(stay_id_test):
        missing = set(stay_id_test) - set(test_wide["stay_id"].astype(int).tolist())
        raise ValueError(
            f"Test rows mismatch after filtering/ordering: "
            f"expected {len(stay_id_test)}, got {test_wide.shape[0]}. "
            f"Missing stay_id count: {len(missing)}"
        )
    print("[OK] Filtered and aligned test_wide:", test_wide.shape)
    X_test = build_X_from_wide(test_wide)
    pred_prob = model.predict_proba(X_test)[:, 1]
    pred_logit = prob_to_logit(pred_prob)
    pred_df = pd.DataFrame({
        "stay_id": stay_id_test,
        "y": y_test,
        "pred_prob": pred_prob.astype(float),
        "pred_logit": pred_logit.astype(float),
    })
    print("[OK] Built pred_df:", pred_df.shape)
    print("     events =", int(pred_df["y"].sum()))
    subgroup_df = pd.read_sql(
        f"""
        SELECT
            stay_id,
            age_ge_65,
            male,
            map_lt_65,
            cr_ge_2,
            glu_ge_180
        FROM {SUBGROUP_VIEW};
        """,
        engine
    )
    subgroup_df["stay_id"] = subgroup_df["stay_id"].astype(int)
    print("[OK] Loaded subgroup view:", subgroup_df.shape)
    analysis_df = pred_df.merge(subgroup_df, on="stay_id", how="inner")
    print("[OK] Built analysis_df:", analysis_df.shape)
    print("     events after join =", int(analysis_df["y"].sum()))
    print("\n[CHECK] n_test vs n_join:", len(pred_df), "vs", len(analysis_df))
    print("[CHECK] events test vs join:", int(pred_df["y"].sum()), "vs", int(analysis_df["y"].sum()))
    print("\n[CHECK] subgroup indicator means:")
    print(analysis_df[["age_ge_65", "male", "map_lt_65", "cr_ge_2", "glu_ge_180"]].mean(numeric_only=True))
    analysis_df.to_csv(OUT_ANALYSIS_CSV, index=False)
    print("\n[OK] Saved analysis_df to:", OUT_ANALYSIS_CSV)

if __name__ == "__main__":
    main()