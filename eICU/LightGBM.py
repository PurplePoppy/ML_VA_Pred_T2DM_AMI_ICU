import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sqlalchemy import create_engine
from lightgbm import LGBMClassifier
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
    classification_report
)

DB_USER = "postgres"
DB_PWD = "123456"
DB_HOST = "localhost"
DB_PORT = "5431"
DB_NAME = "eicu"
TABLE_NAME = "eicu_derived.ami_icustay_wide"
TARGET_COL = "vt_vf_ca_icu"

def load_data():
    conn_str = (
        f"postgresql+psycopg2://{DB_USER}:{DB_PWD}@"
        f"{DB_HOST}:{DB_PORT}/{DB_NAME}"
    )
    engine = create_engine(conn_str)
    sql = f"SELECT * FROM {TABLE_NAME};"
    df = pd.read_sql(sql, engine)
    print("==== 成功读取 eICU 宽表 ====")
    print("数据维度：", df.shape)
    print("前 5 行：")
    print(df.head())
    return df

def build_dataset(df: pd.DataFrame):
    base_drop = [
        "stay_id",
        "patienthealthsystemstayid",
        "patientunitstayid",
        "patienthealthsystemid",
        "hospitalid",
        "unitadmitoffset",
        "unitdischargeoffset",
        "hospitaladmitoffset",
        "hospitaldischargeoffset",
    ]
    outcome_related = [
        TARGET_COL,
        "has_vt_vf_ca",
    ]
    leakage_cols = [
        "actualicumortality",
        "actualhospitalmortality",
        "actualiculos",
        "actualhospitallos",
        "predictedicumortality",
        "predictedhospitalmortality",
    ]
    drop_cols = base_drop + outcome_related + leakage_cols
    drop_cols = [c for c in drop_cols if c in df.columns]
    df = df.dropna(subset=[TARGET_COL])
    y = df[TARGET_COL].astype(int)
    X = df.drop(columns=drop_cols)
    print("\n==== eICU 数据集基本情况（去除泄露列后） ====")
    print("特征维度：", X.shape)
    print("事件发生率 (y=1 比例)：{:.4f}".format(y.mean()))
    numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
    categorical_cols = [c for c in X.columns if c not in numeric_cols]
    print("数值特征个数：", len(numeric_cols))
    print("类别特征个数：", len(categorical_cols))
    print("数值特征示例：", numeric_cols[:10])
    print("类别特征示例：", categorical_cols[:10])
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

def train_and_evaluate_lgbm(X, y, preprocessor):
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )
    print("\n==== 划分训练 / 测试集（eICU） ====")
    print("训练集样本数：", X_train.shape[0])
    print("测试集样本数：", X_test.shape[0])
    n_pos = (y_train == 1).sum()
    n_neg = (y_train == 0).sum()
    w_pos = n_neg / n_pos if n_pos > 0 else 1.0
    class_weight = {0: 1.0, 1: w_pos}
    print(f"class_weight (基于训练集) = {class_weight}")
    lgbm_clf = LGBMClassifier(
        boosting_type="gbdt",
        n_estimators=500,
        learning_rate=0.05,
        num_leaves=31,
        max_depth=-1,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="binary",
        class_weight=class_weight,
        n_jobs=-1,
        random_state=42
    )
    model = Pipeline(steps=[
        ("preprocess", preprocessor),
        ("lgbm", lgbm_clf)
    ])
    print("\n==== 开始训练 LightGBM 模型（eICU） ====")
    model.fit(X_train, y_train)
    print("训练完成。")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    acc = accuracy_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba)
    cm = confusion_matrix(y_test, y_pred)
    print("\n==== 测试集评估结果（LightGBM, eICU） ====")
    print(f"Accuracy : {acc:.4f}")
    print(f"ROC AUC  : {auc:.4f}")
    print("混淆矩阵 [TN, FP; FN, TP]:")
    print(cm)
    print("\n分类报告：")
    print(classification_report(y_test, y_pred, digits=4))
    base_dir = os.path.dirname(os.path.abspath(__file__))
    output_dir = os.path.join(base_dir, "LightGBM")
    os.makedirs(output_dir, exist_ok=True)
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure()
    plt.plot(fpr, tpr, label=f"LightGBM (AUC = {auc:.3f})")
    plt.plot([0, 1], [0, 1], "--")
    plt.xlabel("False Positive Rate")
    plt.ylabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve - LightGBM (eICU)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    roc_path = os.path.join(output_dir, "roc_curve_lgbm_eicu.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    fig, ax = plt.subplots()
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(im, ax=ax)
    ax.set(
        xticks=np.arange(cm.shape[1]),
        yticks=np.arange(cm.shape[0]),
        xticklabels=[0, 1],
        yticklabels=[0, 1],
        xlabel="Predicted label",
        ylabel="True label",
        title="Confusion Matrix - LightGBM (eICU)"
    )
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(
                j, i, format(cm[i, j], "d"),
                ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black"
            )
    fig.tight_layout()
    cm_path = os.path.join(output_dir, "confusion_matrix_lgbm_eicu.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print("\n图像已保存到文件夹：", output_dir)
    print("ROC 曲线 PNG         :", roc_path)
    print("混淆矩阵 PNG        :", cm_path)
    return model

def main():
    df = load_data()
    X, y, numeric_cols, categorical_cols = build_dataset(df)
    preprocessor = build_preprocessor(numeric_cols, categorical_cols)
    _ = train_and_evaluate_lgbm(X, y, preprocessor)

if __name__ == "__main__":
    main()