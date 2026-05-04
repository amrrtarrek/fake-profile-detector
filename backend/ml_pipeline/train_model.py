"""
train_model.py  -  Fake Profile Detector
------------------------------------------
Trains a binary classifier (Random Forest and Neural Network)
on the engineered features, evaluates accuracy with the
pre-split test set, prints classification reports, and
exports the best model as model.pkl.

Usage:
    python train_model.py
"""

import pandas as pd
import numpy as np
import os
import sys
import json
import warnings
warnings.filterwarnings("ignore")

from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.pipeline import Pipeline
import joblib

# -- Paths -----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")

sys.path.insert(0, BASE_DIR)
from dataset_cleaner import clean_dataset
from features import engineer_features, get_feature_columns, get_target_column


def prepare_data():
    """Run the full pipeline: clean -> engineer -> split into X/y."""
    # Step 1: Clean
    train_df, test_df = clean_dataset()

    # Step 2: Engineer features
    train_df = engineer_features(train_df)
    test_df = engineer_features(test_df)

    # Step 3: Extract X and y
    feature_cols = get_feature_columns()
    target_col = get_target_column()

    X_train = train_df[feature_cols].values
    y_train = train_df[target_col].values
    X_test = test_df[feature_cols].values
    y_test = test_df[target_col].values

    print(f"\n  X_train: {X_train.shape}  |  X_test: {X_test.shape}")
    print(f"  Features: {len(feature_cols)}")
    print(f"  Train labels -> Real: {(y_train==0).sum()}, Fake: {(y_train==1).sum()}")
    print(f"  Test labels  -> Real: {(y_test==0).sum()}, Fake: {(y_test==1).sum()}")

    return X_train, X_test, y_train, y_test, feature_cols


def build_models():
    """Define the candidate models."""
    models = {
        "Random Forest": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=200,
                max_depth=12,
                min_samples_split=5,
                min_samples_leaf=2,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced",
            )),
        ]),
        "Neural Network": Pipeline([
            ("scaler", StandardScaler()),
            ("clf", MLPClassifier(
                hidden_layer_sizes=(64, 32),
                activation="relu",
                solver="adam",
                max_iter=500,
                random_state=42,
                early_stopping=True,
                validation_fraction=0.15,
                learning_rate="adaptive",
                alpha=0.001,
            )),
        ]),
    }
    return models


def evaluate_model(name, model, X_train, X_test, y_train, y_test):
    """Train one model and print its evaluation metrics."""
    print(f"\n{'='*50}")
    print(f"  Training: {name}")
    print(f"{'='*50}")

    # Train
    model.fit(X_train, y_train)

    # Predict
    y_pred = model.predict(X_test)
    y_proba = None
    if hasattr(model, "predict_proba"):
        y_proba = model.predict_proba(X_test)[:, 1]

    # Metrics
    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0

    print(f"  Accuracy  : {acc:.4f}")
    print(f"  Precision : {prec:.4f}")
    print(f"  Recall    : {rec:.4f}")
    print(f"  F1-Score  : {f1:.4f}")
    print(f"  AUC-ROC   : {auc:.4f}")

    print(f"\n  Classification Report:")
    print(classification_report(y_test, y_pred, target_names=["Real", "Fake"]))

    cm = confusion_matrix(y_test, y_pred)
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")

    metrics = {
        "name": name,
        "accuracy": round(acc, 4),
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "auc_roc": round(auc, 4),
        "confusion_matrix": cm.tolist(),
    }

    return model, metrics


def show_feature_importances(model, feature_cols):
    """Print top feature importances (for tree-based models)."""
    clf = model.named_steps.get("clf", model)
    if hasattr(clf, "feature_importances_"):
        importances = clf.feature_importances_
        ranked = sorted(
            zip(feature_cols, importances), key=lambda x: x[1], reverse=True
        )
        print("\n  Top 10 Most Important Features:")
        print("  " + "-" * 40)
        for i, (feat, imp) in enumerate(ranked[:10], 1):
            bar = "#" * int(imp * 80)
            print(f"  {i:2d}. {feat:<28} {imp:.4f} {bar}")


def generate_charts(best_model, X_test, y_test, feature_cols, all_metrics):
    """Generate evaluation charts and save as PNG."""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import seaborn as sns
    except ImportError:
        print("  matplotlib/seaborn not installed, skipping charts")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 11))
    fig.suptitle(
        "Fake Profile Detector - Model Evaluation",
        fontsize=16, fontweight="bold",
    )

    # 1 - Confusion Matrix
    y_pred = best_model.predict(X_test)
    cm = confusion_matrix(y_test, y_pred)
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=axes[0, 0],
        xticklabels=["Real", "Fake"], yticklabels=["Real", "Fake"],
    )
    axes[0, 0].set_title("Confusion Matrix")
    axes[0, 0].set_xlabel("Predicted")
    axes[0, 0].set_ylabel("Actual")

    # 2 - ROC Curve
    if hasattr(best_model, "predict_proba"):
        y_proba = best_model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        auc_val = roc_auc_score(y_test, y_proba)
        axes[0, 1].plot(fpr, tpr, color="#2196F3", lw=2, label=f"AUC = {auc_val:.3f}")
        axes[0, 1].plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
        axes[0, 1].set_title("ROC Curve")
        axes[0, 1].set_xlabel("False Positive Rate")
        axes[0, 1].set_ylabel("True Positive Rate")
        axes[0, 1].legend()

    # 3 - Feature Importances
    clf = best_model.named_steps.get("clf", best_model)
    if hasattr(clf, "feature_importances_"):
        imp = clf.feature_importances_
        top_idx = np.argsort(imp)[-10:]
        axes[1, 0].barh(
            [feature_cols[i] for i in top_idx], imp[top_idx], color="#4CAF50"
        )
        axes[1, 0].set_title("Top 10 Feature Importances")
        axes[1, 0].set_xlabel("Importance")

    # 4 - Model Comparison
    names = [m["name"] for m in all_metrics]
    f1s = [m["f1"] for m in all_metrics]
    colors = ["#4CAF50" if f == max(f1s) else "#90CAF9" for f in f1s]
    axes[1, 1].bar(names, f1s, color=colors, edgecolor="white")
    axes[1, 1].set_title("Model Comparison (F1 Score)")
    axes[1, 1].set_ylabel("F1 Score")
    axes[1, 1].set_ylim(0, 1.05)
    for i, v in enumerate(f1s):
        axes[1, 1].text(i, v + 0.02, f"{v:.3f}", ha="center", fontweight="bold")

    plt.tight_layout()
    chart_path = os.path.join(BASE_DIR, "evaluation_charts.png")
    plt.savefig(chart_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"\n  Charts saved: {chart_path}")


def train():
    """Full training pipeline."""
    print("\n" + "#" * 55)
    print("#   FAKE PROFILE DETECTOR - Model Training Pipeline   #")
    print("#" * 55)

    # Prepare data
    X_train, X_test, y_train, y_test, feature_cols = prepare_data()

    # Build and evaluate models
    models = build_models()
    all_metrics = []
    trained = {}

    for name, model in models.items():
        m, metrics = evaluate_model(name, model, X_train, X_test, y_train, y_test)
        trained[name] = m
        all_metrics.append(metrics)

    # Pick best model by F1
    best_metrics = max(all_metrics, key=lambda m: m["f1"])
    best_model = trained[best_metrics["name"]]

    print("\n" + "=" * 50)
    print(f"  BEST MODEL: {best_metrics['name']}")
    print(f"    Accuracy  : {best_metrics['accuracy']}")
    print(f"    F1-Score  : {best_metrics['f1']}")
    print(f"    AUC-ROC   : {best_metrics['auc_roc']}")
    print("=" * 50)

    show_feature_importances(best_model, feature_cols)
    generate_charts(best_model, X_test, y_test, feature_cols, all_metrics)

    # Export model
    joblib.dump(best_model, MODEL_PATH)
    print(f"\n  Model exported: {MODEL_PATH}")

    # Save metrics
    metrics_path = os.path.join(BASE_DIR, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"best_model": best_metrics["name"], "models": all_metrics}, f, indent=2)
    print(f"  Metrics saved: {metrics_path}")

    print("\n  Done! Person B can load model.pkl with:")
    print('    model = joblib.load("model.pkl")')


if __name__ == "__main__":
    train()
