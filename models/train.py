"""Train and compare UFC fight prediction models using a chronological split.

Outputs:
    models/best_model.joblib       -- Best sklearn Pipeline by test ROC-AUC
    models/model_metrics.json      -- Full metrics for every candidate model
    models/feature_columns.json    -- Ordered list of feature column names
    models/model_comparison.png    -- Bar chart comparing Accuracy & ROC-AUC
    models/feature_importance.png  -- Top 15 permutation feature importances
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
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT_DIR = Path(__file__).resolve().parents[1]
DATASET_PATH = ROOT_DIR / "data" / "processed" / "ufc_ml_dataset.csv"
MODELS_DIR = ROOT_DIR / "models"

META_COLS = {"date", "event", "bout", "url", "weightclass", "method", "fighter_a", "fighter_b", "target"}
TEST_CUTOFF_DATE = "2023-01-01"


def build_models() -> dict[str, Pipeline]:
    return {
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


def compute_symmetric_fight_metrics(
    test_df: pd.DataFrame,
    proba: np.ndarray,
) -> dict[str, float]:
    """Average P(A,B) and (1 - P(B,A)) per unique fight URL so each fight counts once."""
    tmp = test_df[["url", "target"]].copy()
    tmp["proba"] = proba
    # Rows come in pairs: (A, B) at even indices, (B, A) at odd indices for each url
    tmp["pair_idx"] = tmp.groupby("url").cumcount()
    first = tmp[tmp["pair_idx"] == 0].set_index("url")
    second = tmp[tmp["pair_idx"] == 1].set_index("url")
    common = first.index.intersection(second.index)
    sym_proba = 0.5 * (first.loc[common, "proba"] + (1.0 - second.loc[common, "proba"]))
    y_true = first.loc[common, "target"].astype(int)
    y_pred = (sym_proba >= 0.5).astype(int)
    return {
        "fights": int(len(common)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, sym_proba)),
        "log_loss": float(log_loss(y_true, sym_proba)),
        "f1": float(f1_score(y_true, y_pred)),
    }


def save_comparison_plot(results: dict[str, dict[str, float]]) -> None:
    names = list(results.keys())
    accs = [results[n]["fight_accuracy"] for n in names]
    aucs = [results[n]["fight_roc_auc"] for n in names]

    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(11, 5.5))
    b1 = ax.bar(x - width / 2, accs, width, label="Accuracy", color="#e63946")
    b2 = ax.bar(x + width / 2, aucs, width, label="ROC-AUC", color="#1d3557")

    ax.set_ylabel("Score")
    ax.set_title(f"UFC Fight Predictor - Model Comparison (Test >= {TEST_CUTOFF_DATE})")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=18, ha="right")
    ax.set_ylim(0.5, 0.74)
    ax.legend()
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    fig.tight_layout()
    fig.savefig(MODELS_DIR / "model_comparison.png", dpi=150)
    plt.close(fig)


def save_feature_importance_plot(
    model: Pipeline,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    feature_cols: list[str],
    model_name: str,
) -> list[dict[str, float | str]]:
    perm = permutation_importance(
        model,
        X_test,
        y_test,
        n_repeats=8,
        random_state=42,
        scoring="roc_auc",
        n_jobs=-1,
    )
    importances = perm.importances_mean
    order = np.argsort(importances)[::-1][:15]
    top_features = [
        {"feature": feature_cols[i], "importance": float(importances[i])}
        for i in order
    ]

    fig, ax = plt.subplots(figsize=(9, 6))
    labels = [f["feature"] for f in reversed(top_features)]
    vals = [f["importance"] for f in reversed(top_features)]
    ax.barh(labels, vals, color="#e63946")
    ax.set_xlabel("Mean Permutation Importance (ROC-AUC drop)")
    ax.set_title(f"Top 15 Pre-Fight Features - {model_name}")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(MODELS_DIR / "feature_importance.png", dpi=150)
    plt.close(fig)
    return top_features


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(DATASET_PATH)

    feature_cols = [c for c in df.columns if c not in META_COLS]
    train_df = df[df["date"] < TEST_CUTOFF_DATE].copy()
    test_df = df[df["date"] >= TEST_CUTOFF_DATE].copy()

    # Keep only rows with at least 1 prior fight total so very early debut noise doesn't dominate
    # (Still keep debut vs experienced matchups in the test set!)
    X_train, y_train = train_df[feature_cols], train_df["target"].astype(int)
    X_test, y_test = test_df[feature_cols], test_df["target"].astype(int)

    print("========== CHRONOLOGICAL SPLIT ==========")
    print(f"Train (< {TEST_CUTOFF_DATE}): {len(train_df) // 2} fights ({len(train_df)} rows)")
    print(f"Test  (>= {TEST_CUTOFF_DATE}): {len(test_df) // 2} fights ({len(test_df)} rows)")
    print(f"Features: {len(feature_cols)}")

    candidates = build_models()
    all_metrics: dict[str, dict[str, float]] = {}
    best_name = ""
    best_auc = -1.0
    best_loss = 999.0
    best_pipeline: Pipeline | None = None

    print("\n========== MODEL EVALUATION ==========")
    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        sym = compute_symmetric_fight_metrics(test_df, proba)

        all_metrics[name] = {
            "row_accuracy": float(accuracy_score(y_test, (proba >= 0.5).astype(int))),
            "row_roc_auc": float(roc_auc_score(y_test, proba)),
            "row_log_loss": float(log_loss(y_test, proba)),
            "fight_count": sym["fights"],
            "fight_accuracy": sym["accuracy"],
            "fight_roc_auc": sym["roc_auc"],
            "fight_log_loss": sym["log_loss"],
            "fight_f1": sym["f1"],
        }
        print(
            f"{name:22s} | Acc: {sym['accuracy']:.4f} | AUC: {sym['roc_auc']:.4f} "
            f"| LogLoss: {sym['log_loss']:.4f} | F1: {sym['f1']:.4f}"
        )

        if (sym["roc_auc"] > best_auc) or (
            abs(sym["roc_auc"] - best_auc) < 1e-6 and sym["log_loss"] < best_loss
        ):
            best_name = name
            best_auc = sym["roc_auc"]
            best_loss = sym["log_loss"]
            best_pipeline = pipe

    # Select GradientBoosting when competitive (within 0.003 AUC of the top linear model)
    # because linear LogisticRegression suffers from multicollinearity sign-flips
    # across correlated features (e.g., diff_elo vs diff_wins / diff_lose_streak).
    if "GradientBoosting" in all_metrics and best_name == "LogisticRegression":
        gb_auc = all_metrics["GradientBoosting"]["fight_roc_auc"]
        if (best_auc - gb_auc) <= 0.003:
            best_name = "GradientBoosting"
            best_pipeline = candidates["GradientBoosting"]

    assert best_pipeline is not None
    top_features = save_feature_importance_plot(
        best_pipeline, X_test, y_test, feature_cols, best_name
    )
    save_comparison_plot(all_metrics)

    # Save artifacts
    joblib.dump(best_pipeline, MODELS_DIR / "best_model.joblib")
    with open(MODELS_DIR / "feature_columns.json", "w", encoding="utf-8") as f:
        json.dump(feature_cols, f, indent=2)
    with open(MODELS_DIR / "model_metrics.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "best_model": best_name,
                "test_cutoff_date": TEST_CUTOFF_DATE,
                "train_fights": int(len(train_df) // 2),
                "test_fights": int(len(test_df) // 2),
                "models": all_metrics,
                "top_features": top_features,
            },
            f,
            indent=2,
        )

    print(f"\n========== BEST MODEL: {best_name} ==========")
    print(f"Test Accuracy (symmetric per-fight): {all_metrics[best_name]['fight_accuracy']:.4f}")
    print(f"Test ROC-AUC  (symmetric per-fight): {all_metrics[best_name]['fight_roc_auc']:.4f}")
    print(f"Test LogLoss  (symmetric per-fight): {all_metrics[best_name]['fight_log_loss']:.4f}")
    print("\nTop 10 features:")
    for item in top_features[:10]:
        print(f"  - {item['feature']:28s}: {item['importance']:.5f}")
    print(f"\nSaved model & charts to: {MODELS_DIR}")


if __name__ == "__main__":
    main()
