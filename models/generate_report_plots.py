"""Generate EDA and evaluation charts for the Machine Learning course report.

Outputs:
    models/eda_overview.png       -- Fights per year & raw OUTCOME positional bias
    models/roc_curves.png         -- ROC curves comparing all 4 models on test set
    models/confusion_matrix.png   -- Confusion matrix of the best saved model
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import (
    GradientBoostingClassifier,
    HistGradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix, roc_auc_score, roc_curve
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
MODELS_DIR = ROOT_DIR / "models"

META_COLS = {"date", "event", "bout", "url", "weightclass", "method", "fighter_a", "fighter_b", "target"}
TEST_CUTOFF_DATE = "2023-01-01"


def make_eda_plot() -> None:
    fights = pd.read_csv(PROCESSED_DIR / "ufc_fights_merged.csv")
    events = pd.read_csv(DATA_DIR / "ufc_event_details.csv")
    events["EVENT"] = events["EVENT"].astype("string").str.strip()
    events["DATE_DT"] = pd.to_datetime(events["DATE"], errors="coerce")
    events = events.drop_duplicates(subset=["EVENT"], keep="first")

    fights["EVENT"] = fights["EVENT_fight"].astype("string").str.strip()
    fights["OUTCOME"] = fights["OUTCOME"].astype("string").str.strip()
    fights = fights.merge(events[["EVENT", "DATE_DT"]], on="EVENT", how="left")
    fights["YEAR"] = fights["DATE_DT"].dt.year

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))

    # Left: fights per year
    by_year = fights.groupby("YEAR").size().dropna()
    axes[0].bar(by_year.index.astype(int), by_year.values, color="#1d3557", width=0.8)
    axes[0].set_title("Số lượng trận đấu UFC theo năm (1993–2026)")
    axes[0].set_xlabel("Năm")
    axes[0].set_ylabel("Số trận")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Right: raw OUTCOME distribution (positional bias)
    oc = fights["OUTCOME"].value_counts()
    colors = ["#e63946" if k == "W/L" else "#457b9d" if k == "L/W" else "#94a3b8" for k in oc.index]
    bars = axes[1].bar(oc.index.astype(str), oc.values, color=colors)
    axes[1].set_title("Phân bố nhãn OUTCOME thô (Thiên lệch vị trí)")
    axes[1].set_xlabel("OUTCOME")
    axes[1].set_ylabel("Số trận")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    total = oc.sum()
    for bar, val in zip(bars, oc.values):
        axes[1].annotate(
            f"{val}\n({val / total * 100:.1f}%)",
            xy=(bar.get_x() + bar.get_width() / 2, val),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8.5,
        )

    fig.tight_layout()
    fig.savefig(MODELS_DIR / "eda_overview.png", dpi=150)
    plt.close(fig)


def compute_symmetric_proba(test_df: pd.DataFrame, proba: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    tmp = test_df[["url", "target"]].copy()
    tmp["proba"] = proba
    tmp["pair_idx"] = tmp.groupby("url").cumcount()
    first = tmp[tmp["pair_idx"] == 0].set_index("url")
    second = tmp[tmp["pair_idx"] == 1].set_index("url")
    common = first.index.intersection(second.index)
    sym_proba = 0.5 * (first.loc[common, "proba"].values + (1.0 - second.loc[common, "proba"].values))
    y_true = first.loc[common, "target"].astype(int).values
    return y_true, sym_proba


def make_eval_plots() -> None:
    df = pd.read_csv(PROCESSED_DIR / "ufc_ml_dataset.csv")
    feature_cols = [c for c in df.columns if c not in META_COLS]
    train_df = df[df["date"] < TEST_CUTOFF_DATE].copy()
    test_df = df[df["date"] >= TEST_CUTOFF_DATE].copy()
    X_train, y_train = train_df[feature_cols], train_df["target"].astype(int)
    X_test = test_df[feature_cols]

    models = {
        "DecisionTree_ID3": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    DecisionTreeClassifier(
                        criterion="entropy",
                        max_depth=6,
                        min_samples_leaf=30,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "DecisionTree_CART": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    DecisionTreeClassifier(
                        criterion="gini",
                        max_depth=6,
                        min_samples_leaf=30,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(C=0.5, max_iter=2000, random_state=42)),
            ]
        ),
        "SVM_RBF": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        C=1.0,
                        kernel="rbf",
                        probability=True,
                        cache_size=500,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=300,
                        max_depth=12,
                        min_samples_leaf=10,
                        random_state=42,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                (
                    "clf",
                    HistGradientBoostingClassifier(
                        max_iter=250,
                        learning_rate=0.05,
                        max_depth=5,
                        min_samples_leaf=30,
                        l2_regularization=1.0,
                        random_state=42,
                    ),
                ),
            ]
        ),
        "GradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    GradientBoostingClassifier(
                        n_estimators=200,
                        learning_rate=0.05,
                        max_depth=3,
                        subsample=0.8,
                        random_state=42,
                    ),
                ),
            ]
        ),
    }

    # ROC curves for all 4 models
    fig, ax = plt.subplots(figsize=(7.5, 6))
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        y_true, sym_proba = compute_symmetric_proba(test_df, proba)
        fpr, tpr, _ = roc_curve(y_true, sym_proba)
        auc = roc_auc_score(y_true, sym_proba)
        ax.plot(fpr, tpr, lw=2, label=f"{name} (AUC = {auc:.4f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Random Guess (AUC = 0.5000)")
    ax.set_xlabel("False Positive Rate (FPR)")
    ax.set_ylabel("True Positive Rate (TPR)")
    ax.set_title(f"Đường cong ROC (Tập test >= {TEST_CUTOFF_DATE})")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.35, linestyle="--")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "roc_curves.png", dpi=150)
    plt.close(fig)

    # Confusion matrix for best saved model
    best_model = joblib.load(MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "model_metrics.json", "r", encoding="utf-8") as f:
        meta = json.load(f)
    best_name = meta["best_model"]

    proba_best = best_model.predict_proba(X_test)[:, 1]
    y_true, sym_proba = compute_symmetric_proba(test_df, proba_best)
    y_pred = (sym_proba >= 0.5).astype(int)
    cm = confusion_matrix(y_true, y_pred)

    fig, ax = plt.subplots(figsize=(5.5, 4.8))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=["B thắng (0)", "A thắng (1)"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False, values_format="d")
    ax.set_title(f"Ma trận nhầm lẫn – {best_name}\n(Test: {len(y_true)} trận >= {TEST_CUTOFF_DATE})")
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "confusion_matrix.png", dpi=150)
    plt.close(fig)


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    make_eda_plot()
    make_eval_plots()
    print("Saved EDA & evaluation plots to:", MODELS_DIR)


if __name__ == "__main__":
    main()
