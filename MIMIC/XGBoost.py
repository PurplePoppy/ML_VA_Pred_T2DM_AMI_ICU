import os
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from xgboost import XGBClassifier
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    accuracy_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "XGBoost")
os.makedirs(OUTPUT_DIR, exist_ok=True)

DB_USER = "postgres"
DB_PWD = "123456"
DB_HOST = "localhost"
DB_PORT = "5431"
DB_NAME = "mimiciv"
TABLE_NAME = "mimiciv_derived.t2dm_ami_icustay_wide"
TARGET_COL = "vt_vf_ca_icu"

def load_data():
    conn_str = (
        f"postgresql+psycopg2://{DB_USER}:{DB_PWD}@"
        f"{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(conn_str)
    sql = f"SELECT * FROM {TABLE_NAME};"
    df = pd.read_sql(sql, engine)
    print("==== 成功读取宽表 ====")
    print("数据维度：", df.shape)
    print("前 5 行：")
    print(df.head())
    return df

def build_dataset(df: pd.DataFrame):
    drop_cols = [
        "subject_id",
        "hadm_id",
        "stay_id",
        "icu_intime",
        "icu_outtime",
        TARGET_COL
    ]
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.dropna(subset=[TARGET_COL])
    X = df.drop(columns=drop_cols)
    y = df[TARGET_COL].astype(int)
    print("\n==== 数据集基本情况 ====")
    print("特征维度：", X.shape)
    print("标签 1 的比例 (事件发生率)：{:.4f}".format(y.mean()))
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    print("数值特征个数：", len(numeric_cols))
    print("类别特征个数：", len(categorical_cols))
    return X, y, numeric_cols, categorical_cols

def build_preprocessor(numeric_cols, categorical_cols):
    numeric_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    categorical_transformer = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ])
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ]
    )
    return preprocessor

def train_xgboost(X, y, preprocessor):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print("\n==== 划分训练/测试集 ====")
    print("训练集样本数：", X_train.shape[0])
    print("测试集样本数：", X_test.shape[0])
    n_pos = y_train.sum()
    n_neg = (y_train == 0).sum()
    scale_pos_weight = float(n_neg) / float(n_pos) if n_pos > 0 else 1.0
    print(f"scale_pos_weight: {scale_pos_weight:.3f}")
    xgb = XGBClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=4,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary:logistic",
        eval_metric="logloss",
        scale_pos_weight=scale_pos_weight,
        n_jobs=-1,
        random_state=42,
        tree_method="hist",
    )
    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("xgb", xgb)
    ])
    print("\n==== 开始训练 XGBoost 模型 ====")
    model.fit(X_train, y_train)
    print("训练完成。")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    print("\n==== 测试集评估结果（XGBoost） ====")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("混淆矩阵 [TN, FP; FN, TP]:")
    print(cm)
    print("\n分类报告：")
    print(classification_report(y_test, y_pred, digits=4))
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, color="navy", label=f"XGBoost (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--", color="grey")
    plt.xlabel("False Positive Rate")
    plt.ylabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - XGBoost")
    plt.legend()
    plt.tight_layout()
    roc_path = os.path.join(OUTPUT_DIR, "roc_curve_xgb.png")
    plt.savefig(roc_path, dpi=300)
    plt.show()
    fig, ax = plt.subplots()
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=[0, 1])
    disp.plot(cmap="Blues", ax=ax, colorbar=True)
    ax.set_title("Confusion Matrix - XGBoost")
    fig.tight_layout()
    cm_path = os.path.join(OUTPUT_DIR, "confusion_matrix_xgb.png")
    fig.savefig(cm_path, dpi=300)
    plt.show()
    print("\n图像已保存到文件夹：", OUTPUT_DIR)
    print("ROC 曲线 PNG         :", roc_path)
    print("混淆矩阵 PNG        :", cm_path)
    return model

def main():
    df = load_data()
    X, y, numeric_cols, categorical_cols = build_dataset(df)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    _ = train_xgboost(X, y, preprocessor)

if __name__ == "__main__":
    main()