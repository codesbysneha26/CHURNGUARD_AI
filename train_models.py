"""
CHURNGUARD AI - Step 3: Machine Learning Model Training & Evaluation

This script:
1. Inspects cleaned_telco_churn.csv (read-only; never modifies it).
2. Converts Churn ('Yes'/'No') into binary target y (1/0) and separates features X.
3. Splits data 80:20 (stratify=y, random_state=42) BEFORE any preprocessing to prevent leakage.
4. Builds two Scikit-learn Pipelines (fresh ColumnTransformer preprocessor + classifier):
   - Logistic Regression
   - Random Forest Classifier
5. Fits both models ONLY on training data and evaluates both on the exact same test set.
6. Computes Accuracy, Precision, Recall, F1-score, ROC-AUC, and Confusion Matrix.
7. Selects the best model considering ROC-AUC, F1-score, and Recall together.
8. Saves:
   - models/churn_model.joblib (complete preprocessing + winning model pipeline)
   - models/model_metrics.json (all evaluation metrics & metadata)
   - assets/confusion_matrix_comparison.html (interactive Plotly side-by-side heatmaps)
   - assets/roc_curve_comparison.html (interactive Plotly overlaid ROC curves)
9. Reloads the saved model from disk and independently verifies predictions, JSON, and charts.
"""

from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


BASE_DIR = Path(__file__).resolve().parent
CLEAN_CSV = BASE_DIR / "cleaned_telco_churn.csv"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

MODEL_PATH = MODELS_DIR / "churn_model.joblib"
METRICS_PATH = MODELS_DIR / "model_metrics.json"
CM_CHART_PATH = ASSETS_DIR / "confusion_matrix_comparison.html"
ROC_CHART_PATH = ASSETS_DIR / "roc_curve_comparison.html"

RANDOM_STATE = 42
TEST_SIZE = 0.20


def print_section(title: str) -> None:
    print("\n" + "=" * 76)
    print(title)
    print("=" * 76)


def build_preprocessor(
    continuous_cols: list[str],
    binary_num_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Create a fresh preprocessing ColumnTransformer (fitted later only on X_train)."""
    return ColumnTransformer(
        transformers=[
            ("num_scaled", StandardScaler(), continuous_cols),
            ("num_binary", "passthrough", binary_num_cols),
            ("cat_onehot", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
        ],
        remainder="drop",
    )


def evaluate_model(model: Pipeline, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
    """Evaluate a fitted pipeline on the held-out test set."""
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]

    cm = confusion_matrix(y_test, y_pred)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())
    fpr, tpr, _ = roc_curve(y_test, y_proba)

    metrics = {
        "accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1_score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_test, y_proba)), 4),
        "confusion_matrix": {
            "matrix": [[tn, fp], [fn, tp]],
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "tp": tp,
        },
    }
    return {"metrics": metrics, "fpr": fpr, "tpr": tpr, "y_pred": y_pred, "y_proba": y_proba}


def select_best_model(results: dict[str, dict]) -> tuple[str, str]:
    """
    Select the winning model using ROC-AUC, F1-score, and Recall together.
    Uses the mean of (ROC-AUC, F1-score, Recall) with ROC-AUC then Recall as tie-breakers.
    """
    scores = {}
    for name, res in results.items():
        m = res["metrics"]
        composite = (m["roc_auc"] + m["f1_score"] + m["recall"]) / 3.0
        scores[name] = (composite, m["roc_auc"], m["recall"], m["f1_score"])

    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    winner = ranked[0][0]
    runner_up = ranked[1][0]

    wm = results[winner]["metrics"]
    rm = results[runner_up]["metrics"]

    wins = [
        label
        for key, label in [
            ("roc_auc", "ROC-AUC"),
            ("f1_score", "F1-score"),
            ("recall", "Recall"),
        ]
        if wm[key] > rm[key]
    ]
    ties = [
        label
        for key, label in [
            ("roc_auc", "ROC-AUC"),
            ("f1_score", "F1-score"),
            ("recall", "Recall"),
        ]
        if wm[key] == rm[key]
    ]

    reason_parts = [
        f"Combined score mean(ROC-AUC, F1, Recall) = {ranked[0][1][0]:.4f} vs {ranked[1][1][0]:.4f}."
    ]
    if wins:
        reason_parts.append(f"Higher on: {', '.join(wins)}.")
    if ties:
        reason_parts.append(f"Tied on: {', '.join(ties)}.")
    if len(wins) < 3:
        losses = [
            label
            for key, label in [
                ("roc_auc", "ROC-AUC"),
                ("f1_score", "F1-score"),
                ("recall", "Recall"),
            ]
            if wm[key] < rm[key]
        ]
        if losses:
            reason_parts.append(f"Lower on: {', '.join(losses)} (trade-off documented).")

    return winner, " ".join(reason_parts)


def verify_plotly_html(path: Path, expected_title_substr: str, expected_types: list[str]) -> tuple[bool, str]:
    """Verify a Plotly HTML file exists, is non-empty, and decodes valid Plotly.newPlot JSON."""
    if not path.exists() or path.stat().st_size == 0:
        return False, "file missing or empty"

    text = path.read_text(encoding="utf-8", errors="ignore")
    if "<html" not in text.lower() or "</html>" not in text.lower():
        return False, "missing HTML tags"

    marker = "Plotly.newPlot("
    idx = text.find(marker)
    if idx == -1:
        return False, "missing Plotly.newPlot call"

    decoder = json.JSONDecoder()
    try:
        s = text[idx + len(marker) :].lstrip()
        _, end1 = decoder.raw_decode(s)
        s2 = s[end1:].lstrip().lstrip(",").lstrip()
        traces, end2 = decoder.raw_decode(s2)
        s3 = s2[end2:].lstrip().lstrip(",").lstrip()
        layout, _ = decoder.raw_decode(s3)
    except Exception as exc:
        return False, f"JSON decode error: {exc}"

    trace_types = [tr.get("type") for tr in traces]
    title_text = layout.get("title", {}).get("text", "")
    title_ok = expected_title_substr in title_text
    types_ok = trace_types == expected_types
    ok = title_ok and types_ok and len(traces) > 0
    return ok, (
        f"{path.stat().st_size:,} bytes | types={trace_types} | title_ok={title_ok}"
    )


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Inspect cleaned dataset (read-only)
    # ------------------------------------------------------------------
    if not CLEAN_CSV.exists():
        print(f"ERROR: Cleaned dataset not found at {CLEAN_CSV}")
        return 1

    print_section("1. INSPECT CLEANED DATASET")
    df = pd.read_csv(CLEAN_CSV)
    print(f"Loaded: {CLEAN_CSV.name}")
    print(f"Shape: {df.shape[0]} rows x {df.shape[1]} columns")
    print(f"Missing values: {int(df.isna().sum().sum())}")
    print(f"customerID present: {'customerID' in df.columns}")
    print(f"Churn unique values: {sorted(df['Churn'].unique().tolist())}")

    if "customerID" in df.columns:
        print("ERROR: customerID should not be in cleaned_telco_churn.csv.")
        return 1
    if int(df.isna().sum().sum()) != 0:
        print("ERROR: Cleaned dataset unexpectedly contains missing values.")
        return 1
    if set(df["Churn"].unique().tolist()) != {"No", "Yes"}:
        print("ERROR: Churn must contain only 'No' and 'Yes'.")
        return 1

    # ------------------------------------------------------------------
    # 2. Separate features (X) and binary target (y)
    # ------------------------------------------------------------------
    print_section("2. PREPARE FEATURES (X) AND TARGET (y)")
    y = (df["Churn"] == "Yes").astype(int)
    X = df.drop(columns=["Churn"])

    continuous_cols = ["tenure", "MonthlyCharges", "TotalCharges"]
    binary_num_cols = ["SeniorCitizen"]
    categorical_cols = X.select_dtypes(include=["object", "string"]).columns.tolist()

    # Verify every column is accounted for
    assigned_cols = set(continuous_cols + binary_num_cols + categorical_cols)
    if assigned_cols != set(X.columns):
        missing = set(X.columns) - assigned_cols
        print(f"ERROR: Unassigned feature columns: {missing}")
        return 1

    print(f"Total input features: {X.shape[1]}")
    print(f"  - Continuous numeric (StandardScaler): {continuous_cols}")
    print(f"  - Binary numeric (passthrough):        {binary_num_cols}")
    print(f"  - Categorical (OneHotEncoder):         {len(categorical_cols)} columns -> {categorical_cols}")
    print(f"Target y counts: 0 (No) = {int((y == 0).sum())}, 1 (Yes) = {int((y == 1).sum())}")

    # ------------------------------------------------------------------
    # 3. Split data FIRST (80:20, stratified, reproducible)
    # ------------------------------------------------------------------
    print_section("3. STRATIFIED TRAIN / TEST SPLIT (NO DATA LEAKAGE)")
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"Training set: {X_train.shape[0]} rows ({len(X_train) / len(X) * 100:.1f}%) | Churn rate: {y_train.mean() * 100:.2f}%")
    print(f"Test set:     {X_test.shape[0]} rows ({len(X_test) / len(X) * 100:.1f}%) | Churn rate: {y_test.mean() * 100:.2f}%")
    print("Note: Scaler and OneHotEncoder are placed INSIDE each Pipeline and fitted")
    print("      ONLY on X_train. X_test is untouched until final evaluation.")

    # ------------------------------------------------------------------
    # 4. Build & train both Scikit-learn Pipelines
    # ------------------------------------------------------------------
    print_section("4. TRAIN MODELS")
    models = {
        "Logistic Regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(continuous_cols, binary_num_cols, categorical_cols)),
                ("classifier", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(continuous_cols, binary_num_cols, categorical_cols)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=10,
                        min_samples_leaf=5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
    }

    results = {}
    for name, pipeline in models.items():
        print(f"Training {name}...")
        pipeline.fit(X_train, y_train)
        eval_out = evaluate_model(pipeline, X_test, y_test)
        results[name] = eval_out
        print(f"  Done. Test ROC-AUC = {eval_out['metrics']['roc_auc']:.4f}, F1 = {eval_out['metrics']['f1_score']:.4f}, Recall = {eval_out['metrics']['recall']:.4f}")

    # ------------------------------------------------------------------
    # 5. Compare models & select the winner
    # ------------------------------------------------------------------
    print_section("5. MODEL COMPARISON ON THE SAME TEST SET (n = 1,409)")
    header = f"{'Model':<22} {'Accuracy':>9} {'Precision':>10} {'Recall':>8} {'F1-score':>9} {'ROC-AUC':>8} {'Mean(AUC,F1,Rec)':>17}"
    print(header)
    print("-" * len(header))
    for name, res in results.items():
        m = res["metrics"]
        comp = (m["roc_auc"] + m["f1_score"] + m["recall"]) / 3.0
        print(
            f"{name:<22} {m['accuracy']:>9.4f} {m['precision']:>10.4f} "
            f"{m['recall']:>8.4f} {m['f1_score']:>9.4f} {m['roc_auc']:>8.4f} {comp:>17.4f}"
        )

    print("\nConfusion Matrices (rows=Actual, cols=Predicted):")
    for name, res in results.items():
        cm = res["metrics"]["confusion_matrix"]
        print(f"  {name}: TN={cm['tn']}, FP={cm['fp']}, FN={cm['fn']}, TP={cm['tp']}")

    winner_name, selection_reason = select_best_model(results)
    winner_pipeline = models[winner_name]
    print(f"\nSelected Best Model: {winner_name}")
    print(f"Reason: {selection_reason}")
    print("Note: Neither model is perfect — false positives and false negatives still occur.")

    # ------------------------------------------------------------------
    # 6. Save winning pipeline (Joblib) & metrics (JSON)
    # ------------------------------------------------------------------
    print_section("6. SAVE MODEL, METRICS & EVALUATION CHARTS")
    MODELS_DIR.mkdir(exist_ok=True)
    ASSETS_DIR.mkdir(exist_ok=True)

    joblib.dump(winner_pipeline, MODEL_PATH)
    print(f"Saved complete pipeline: {MODEL_PATH} ({MODEL_PATH.stat().st_size:,} bytes)")

    category_options = {
        col: sorted(df[col].unique().tolist())
        for col in categorical_cols
    }
    numeric_ranges = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in continuous_cols + binary_num_cols
    }

    metrics_payload = {
        "project": "CHURNGUARD AI",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": CLEAN_CSV.name,
        "target_column": "Churn",
        "target_mapping": {"No": 0, "Yes": 1},
        "split": {
            "strategy": "train_test_split (stratified)",
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": round(float(y_train.mean()), 4),
            "test_churn_rate": round(float(y_test.mean()), 4),
        },
        "preprocessing": {
            "continuous_numeric_scaled": continuous_cols,
            "binary_numeric_passthrough": binary_num_cols,
            "categorical_onehot": categorical_cols,
            "scaler": "StandardScaler",
            "encoder": "OneHotEncoder(handle_unknown='ignore')",
            "fitted_on": "X_train only (inside Pipeline)",
        },
        "feature_columns": X.columns.tolist(),
        "category_options": category_options,
        "numeric_ranges": numeric_ranges,
        "models": {
            name: res["metrics"]
            for name, res in results.items()
        },
        "selected_model": winner_name,
        "selection_criteria": "ROC-AUC, F1-score, and Recall considered together (mean score with ROC-AUC and Recall tie-breakers)",
        "selection_reason": selection_reason,
        "model_file": str(MODEL_PATH.relative_to(BASE_DIR)).replace("\\", "/"),
    }

    METRICS_PATH.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    print(f"Saved metrics JSON:      {METRICS_PATH} ({METRICS_PATH.stat().st_size:,} bytes)")

    # Chart 1: Side-by-side Confusion Matrices
    cm_fig = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=[
            f"Logistic Regression (AUC: {results['Logistic Regression']['metrics']['roc_auc']:.3f})",
            f"Random Forest (AUC: {results['Random Forest']['metrics']['roc_auc']:.3f})",
        ],
        horizontal_spacing=0.14,
    )

    for col_idx, name in enumerate(["Logistic Regression", "Random Forest"], start=1):
        cm_dict = results[name]["metrics"]["confusion_matrix"]
        z_vals = cm_dict["matrix"]
        labels = [
            [f"TN<br>{cm_dict['tn']}", f"FP<br>{cm_dict['fp']}"],
            [f"FN<br>{cm_dict['fn']}", f"TP<br>{cm_dict['tp']}"],
        ]
        cm_fig.add_trace(
            go.Heatmap(
                z=z_vals,
                x=["Predicted: No", "Predicted: Yes"],
                y=["Actual: No", "Actual: Yes"],
                text=labels,
                texttemplate="%{text}",
                textfont={"size": 14},
                colorscale="Blues",
                showscale=(col_idx == 2),
                hovertemplate="%{y}<br>%{x}<br>Count: %{z}<extra>" + name + "</extra>",
            ),
            row=1,
            col=col_idx,
        )
        cm_fig.update_yaxes(autorange="reversed", row=1, col=col_idx)

    cm_fig.update_layout(
        title=dict(
            text="Confusion Matrix Comparison (Test Set: 1,409 Customers)",
            x=0.5,
        ),
        template="plotly_white",
        height=460,
    )
    cm_fig.write_html(CM_CHART_PATH)
    print(f"Saved confusion chart:   {CM_CHART_PATH} ({CM_CHART_PATH.stat().st_size:,} bytes)")

    # Chart 2: Overlaid ROC Curves
    roc_fig = go.Figure()
    line_colors = {
        "Logistic Regression": "#2E86AB",
        "Random Forest": "#E05A47",
    }
    for name in ["Logistic Regression", "Random Forest"]:
        auc_val = results[name]["metrics"]["roc_auc"]
        roc_fig.add_trace(
            go.Scatter(
                x=results[name]["fpr"],
                y=results[name]["tpr"],
                mode="lines",
                name=f"{name} (AUC = {auc_val:.4f})",
                line=dict(width=3, color=line_colors[name]),
                hovertemplate="FPR: %{x:.3f}<br>TPR (Recall): %{y:.3f}<extra>" + name + "</extra>",
            )
        )

    roc_fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Guess Baseline (AUC = 0.5000)",
            line=dict(dash="dash", width=2, color="gray"),
            hoverinfo="skip",
        )
    )
    roc_fig.update_layout(
        title=dict(text="ROC Curve Comparison (Test Set: 1,409 Customers)", x=0.5),
        xaxis_title="False Positive Rate (1 - Specificity)",
        yaxis_title="True Positive Rate (Recall)",
        template="plotly_white",
        legend=dict(x=0.55, y=0.12),
        height=500,
    )
    roc_fig.write_html(ROC_CHART_PATH)
    print(f"Saved ROC curve chart:   {ROC_CHART_PATH} ({ROC_CHART_PATH.stat().st_size:,} bytes)")

    # ------------------------------------------------------------------
    # 7. Independent post-save verification
    # ------------------------------------------------------------------
    print_section("7. INDEPENDENT POST-SAVE VERIFICATION")

    # Reload model fresh from disk
    reloaded_model = joblib.load(MODEL_PATH)
    sample_X = X_test.iloc[:5]
    in_mem_pred = winner_pipeline.predict(sample_X)
    in_mem_proba = winner_pipeline.predict_proba(sample_X)
    reloaded_pred = reloaded_model.predict(sample_X)
    reloaded_proba = reloaded_model.predict_proba(sample_X)

    preds_match = bool(np.array_equal(in_mem_pred, reloaded_pred))
    probas_match = bool(np.allclose(in_mem_proba, reloaded_proba, atol=1e-12))

    # Test with a brand-new hypothetical raw customer dictionary
    hypothetical_customer = pd.DataFrame(
        [
            {
                "gender": "Female",
                "SeniorCitizen": 0,
                "Partner": "No",
                "Dependents": "No",
                "tenure": 2,
                "PhoneService": "Yes",
                "MultipleLines": "No",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "OnlineBackup": "No",
                "DeviceProtection": "No",
                "TechSupport": "No",
                "StreamingTV": "Yes",
                "StreamingMovies": "No",
                "Contract": "Month-to-month",
                "PaperlessBilling": "Yes",
                "PaymentMethod": "Electronic check",
                "MonthlyCharges": 85.0,
                "TotalCharges": 170.0,
            }
        ]
    )
    hyp_pred = int(reloaded_model.predict(hypothetical_customer)[0])
    hyp_proba = float(reloaded_model.predict_proba(hypothetical_customer)[0, 1])
    hyp_ok = hyp_pred in (0, 1) and 0.0 <= hyp_proba <= 1.0

    # Verify JSON metrics file
    loaded_metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    json_ok = (
        loaded_metrics.get("selected_model") == winner_name
        and set(loaded_metrics.get("models", {}).keys()) == {"Logistic Regression", "Random Forest"}
        and len(loaded_metrics.get("feature_columns", [])) == 19
    )

    # Verify Plotly HTML charts
    cm_ok, cm_detail = verify_plotly_html(
        CM_CHART_PATH,
        "Confusion Matrix Comparison",
        ["heatmap", "heatmap"],
    )
    roc_ok, roc_detail = verify_plotly_html(
        ROC_CHART_PATH,
        "ROC Curve Comparison",
        ["scatter", "scatter", "scatter"],
    )

    checks = [
        ("Saved model file exists and is non-empty", MODEL_PATH.exists() and MODEL_PATH.stat().st_size > 0, f"{MODEL_PATH.stat().st_size:,} bytes"),
        ("Reloaded model is a Scikit-learn Pipeline", isinstance(reloaded_model, Pipeline), type(reloaded_model).__name__),
        ("Reloaded predictions match in-memory predictions", preds_match, f"sample={reloaded_pred.tolist()}"),
        ("Reloaded probabilities match in-memory probabilities", probas_match, f"sample_p1={[round(float(x), 4) for x in reloaded_proba[:, 1]]}"),
        ("Raw hypothetical customer prediction works", hyp_ok, f"pred={hyp_pred} ({'Yes' if hyp_pred == 1 else 'No'}), churn_prob={hyp_proba:.4f}"),
        ("Metrics JSON loads cleanly with all required fields", json_ok, f"{METRICS_PATH.stat().st_size:,} bytes"),
        ("Confusion matrix chart HTML is valid Plotly content", cm_ok, cm_detail),
        ("ROC curve chart HTML is valid Plotly content", roc_ok, roc_detail),
    ]

    all_passed = True
    for check_name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {check_name} ({detail})")
        if not passed:
            all_passed = False

    if not all_passed:
        print("\nVERIFICATION FAILED: Stopping.")
        return 2

    print("\nALL 8 POST-SAVE VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
