import os
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(BASE_DIR, "Logistic_Subgroup")
os.makedirs(OUT_DIR, exist_ok=True)
MODEL_PATH = os.path.join(OUT_DIR, "best_model_logistic.joblib")
TEST_ID_PATH = os.path.join(OUT_DIR, "eicu_test_ids_labels.csv")
FEATURE_COL_PATH = os.path.join(OUT_DIR, "feature_cols.txt")
BEST_PARAM_PATH = os.path.join(OUT_DIR, "best_params.txt")
ROC_PATH = os.path.join(OUT_DIR, "roc_curve_logistic_eicu.png")
CM_PATH = os.path.join(OUT_DIR, "confusion_matrix_logistic_eicu.png")

DB_USER = "postgres"
DB_PWD = "123456"
DB_HOST = "localhost"
DB_PORT = "5431"
DB_NAME = "eicu"
TABLE_NAME = "eicu_derived.ami_icustay_wide"
CANDIDATE_TARGETS = ["vt_vf_ca_icu", "has_vt_vf_ca"]

def load_data():
    conn_str = f"postgresql+psycopg2://{DB_USER}:{DB_PWD}@{DB_HOST}:{DB_PORT}/{DB_NAME}"
    engine = create_engine(conn_str)
    df = pd.read_sql(f"SELECT * FROM {TABLE_NAME};", engine)
    print("==== 成功读取 eICU 宽表 ====")
    print("数据维度：", df.shape)
    print("前 5 行：")
    print(df.head())
    return df

def detect_target_col(df: pd.DataFrame) -> str:
    for c in CANDIDATE_TARGETS:
        if c in df.columns:
            return c
    raise KeyError(f"None of the candidate target columns exist: {CANDIDATE_TARGETS}")

def build_dataset(df: pd.DataFrame, target_col: str):
    if "stay_id" not in df.columns:
        raise KeyError("stay_id 不存在，请检查 eicu_derived.ami_icustay_wide")
    df = df.dropna(subset=[target_col]).copy()
    sort_cols = [c for c in ["stay_id", "hospitalid", "patienthealthsystemstayid",
                            "hospitaladmitoffset", "unitdischargeoffset"] if c in df.columns]
    if len(sort_cols) == 0:
        sort_cols = ["stay_id"]
    df = df.sort_values(sort_cols, kind="mergesort").reset_index(drop=True)
    df["stay_id"] = df["stay_id"].astype(int)
    df["stay_rank"] = df.groupby("stay_id").cumcount()
    df["stay_row_id"] = df["stay_id"].astype(str) + "_" + df["stay_rank"].astype(str)
    stay_row_id = df["stay_row_id"].values
    y = df[target_col].astype(int).values
    base_drop = [
        "stay_id",
        "stay_rank",
        "stay_row_id",
        "patienthealthsystemstayid",
        "patientunitstayid",
        "patienthealthsystemid",
        "hospitalid",
        "unitadmitoffset",
        "unitdischargeoffset",
        "hospitaladmitoffset",
        "hospitaldischargeoffset",
    ]
    outcome_related = [target_col, "has_vt_vf_ca", "vt_vf_ca_icu"]
    leakage_cols = [
        "actualicumortality",
        "actualhospitalmortality",
        "actualiculos",
        "actualhospitallos",
        "predictedicumortality",
        "predictedhospitalmortality",
    ]
    drop_cols = [c for c in (base_drop + outcome_related + leakage_cols) if c in df.columns]
    X = df.drop(columns=drop_cols)
    print("\n==== eICU 数据集基本情况（去除泄露列后） ====")
    print("使用的 label 列：", target_col)
    print("特征维度：", X.shape)
    print("事件发生率 (y=1 比例)：{:.4f}".format(y.mean()))
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    print("数值特征个数：", len(numeric_cols))
    print("类别特征个数：", len(categorical_cols))
    print("数值特征示例：", numeric_cols[:10])
    print("类别特征示例：", categorical_cols[:10])
    return X, y, stay_row_id, numeric_cols, categorical_cols

def build_preprocessor(numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    return ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )

def train_and_evaluate_logistic(X, y, stay_row_id, preprocessor):
    X_train, X_test, y_train, y_test, id_train, id_test = train_test_split(
        X, y, stay_row_id,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print("\n==== 划分训练 / 测试集（eICU） ====")
    print("训练集样本数：", X_train.shape[0], " events =", int(y_train.sum()))
    print("测试集样本数：", X_test.shape[0], " events =", int(y_test.sum()))
    clf = LogisticRegression(
        penalty="l2",
        C=0.5,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",
        n_jobs=-1,
        random_state=42
    )
    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("clf", clf)
    ])
    print("\n==== 开始训练 Logistic 模型（eICU） ====")
    model.fit(X_train, y_train)
    print("训练完成。")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    print("\n==== 测试集评估结果（Logistic, eICU） ====")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("混淆矩阵 [TN, FP; FN, TP]:")
    print(cm)
    print("\n分类报告：")
    print(classification_report(y_test, y_pred, digits=4))
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"Logistic (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - Logistic (eICU)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(ROC_PATH, dpi=300)
    plt.close()
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap="Blues", ax=ax, colorbar=True)
    ax.set_title("Confusion Matrix - Logistic (eICU)")
    fig.tight_layout()
    fig.savefig(CM_PATH, dpi=300)
    plt.close(fig)
    joblib.dump(model, MODEL_PATH)
    print("\n[Saved] best_model:", MODEL_PATH)
    pd.DataFrame({
        "stay_row_id": id_test,
        "y": y_test.astype(int),
    }).to_csv(TEST_ID_PATH, index=False)
    print("[Saved] test ids/labels:", TEST_ID_PATH)
    with open(FEATURE_COL_PATH, "w", encoding="utf-8") as f:
        for col in X.columns.tolist():
            f.write(col + "\n")
    print("[Saved] feature cols:", FEATURE_COL_PATH)
    with open(BEST_PARAM_PATH, "w", encoding="utf-8") as f:
        f.write("LogisticRegression fixed params:\n")
        f.write("penalty=l2\nC=0.5\nsolver=lbfgs\nmax_iter=1000\nclass_weight=balanced\nrandom_state=42\n")
        f.write(f"\nTest_Accuracy={acc}\nTest_AUC={auc}\n")
    print("[Saved] best params:", BEST_PARAM_PATH)
    return model

def main():
    df = load_data()
    target_col = detect_target_col(df)
    X, y, stay_row_id, numeric_cols, categorical_cols = build_dataset(df, target_col)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    _ = train_and_evaluate_logistic(X, y, stay_row_id, preprocessor)

if __name__ == "__main__":
    main()