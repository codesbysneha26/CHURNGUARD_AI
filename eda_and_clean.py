"""
CHURNGUARD AI - Step 2: Dataset Inspection, Cleaning & Exploratory Data Analysis (EDA)

This script:
1. Reads the original Kaggle CSV file (read-only; never modifies it).
2. Inspects shape, columns, data types, missing values, blanks, and duplicates.
3. Cleans a copy of the data:
   - Trims accidental leading/trailing spaces in text columns.
   - Converts TotalCharges safely to numeric (float).
   - Fills the 11 blank TotalCharges values (all tenure=0, Churn=No) with 0.0.
   - Drops customerID (an identifier, not a predictive feature).
   - Keeps Churn as 'Yes' / 'No' for readability.
4. Runs EDA (summary statistics, Churn distribution, category churn rates, data-quality checks).
5. Saves cleaned_telco_churn.csv and 7 interactive Plotly HTML charts in assets/.
6. Verifies the saved cleaned dataset and reports pass/fail checks.
"""

from pathlib import Path
import sys
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


BASE_DIR = Path(__file__).resolve().parent
RAW_CSV = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
CLEAN_CSV = BASE_DIR / "cleaned_telco_churn.csv"
ASSETS_DIR = BASE_DIR / "assets"

EXPECTED_ROWS = 7043
EXPECTED_CLEAN_COLS = 20
EXPECTED_CHURN_NO = 5174
EXPECTED_CHURN_YES = 1869


def print_section(title: str) -> None:
    print("\n" + "=" * 72)
    print(title)
    print("=" * 72)


def main() -> int:
    # ------------------------------------------------------------------
    # 1. Load original CSV (read-only)
    # ------------------------------------------------------------------
    if not RAW_CSV.exists():
        print(f"ERROR: Original dataset not found at {RAW_CSV}")
        return 1

    print_section("1. RAW DATASET INSPECTION")
    raw_df = pd.read_csv(RAW_CSV)
    print(f"Loaded: {RAW_CSV.name}")
    print(f"Shape: {raw_df.shape[0]} rows x {raw_df.shape[1]} columns")
    print("\nColumn names:")
    print(list(raw_df.columns))

    print("\nData types (raw):")
    print(raw_df.dtypes.to_string())

    print("\nExact missing values (NaN) per column (raw):")
    print(raw_df.isna().sum().to_string())

    # Check whitespace-only cells in text columns
    text_cols_raw = raw_df.select_dtypes(include=["object", "string"]).columns.tolist()
    ws_counts = {
        col: int(raw_df[col].dropna().astype(str).str.strip().eq("").sum())
        for col in text_cols_raw
    }
    print("\nWhitespace-only (hidden blank) values per text column:")
    for col, count in ws_counts.items():
        if count > 0:
            print(f"  - {col}: {count}")
    if sum(ws_counts.values()) == 0:
        print("  - None found")

    raw_dup_rows = int(raw_df.duplicated().sum())
    raw_dup_ids = int(raw_df["customerID"].duplicated().sum())
    print(f"\nDuplicate full rows (raw, with customerID): {raw_dup_rows}")
    print(f"Duplicate customerID values (raw): {raw_dup_ids}")

    # ------------------------------------------------------------------
    # 2. Clean a separate copy
    # ------------------------------------------------------------------
    print_section("2. DATA CLEANING STEPS")
    df = raw_df.copy()

    # Step 2a: Strip leading/trailing spaces from text columns
    text_cols = df.select_dtypes(include=["object", "string"]).columns.tolist()
    for col in text_cols:
        df[col] = df[col].astype("string").str.strip()
    print(f"[Step A] Trimmed leading/trailing spaces in {len(text_cols)} text columns.")

    # Step 2b: Convert TotalCharges safely to numeric
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    blank_tc_mask = df["TotalCharges"].isna()
    blank_tc_count = int(blank_tc_mask.sum())
    print(f"[Step B] Converted TotalCharges to numeric (float64). Blank/invalid values turned into NaN: {blank_tc_count}")

    # Inspect the rows that became NaN before filling
    blank_tc_tenures = sorted(df.loc[blank_tc_mask, "tenure"].unique().tolist())
    blank_tc_churn = sorted(df.loc[blank_tc_mask, "Churn"].unique().tolist())
    print(f"         For those {blank_tc_count} rows -> tenure values: {blank_tc_tenures}, Churn values: {blank_tc_churn}")

    # Step 2c: Fill blank TotalCharges with 0.0
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0).astype("float64")
    print(f"[Step C] Filled {blank_tc_count} missing TotalCharges values with 0.0 (brand-new tenure=0 customers).")

    # Step 2d: Remove customerID from cleaned dataset
    if "customerID" in df.columns:
        df = df.drop(columns=["customerID"])
        print("[Step D] Dropped customerID (identifier column, not useful for ML prediction).")

    # Keep Churn strictly as 'Yes' / 'No'
    print("[Step E] Kept Churn as 'Yes' / 'No' in the cleaned dataset for readability.")

    # Check duplicate feature rows after dropping customerID
    clean_dup_rows = int(df.duplicated().sum())
    print(f"         Duplicate rows after dropping customerID: {clean_dup_rows}")

    # ------------------------------------------------------------------
    # 3. Exploratory Data Analysis (EDA) & Data-Quality Issues
    # ------------------------------------------------------------------
    print_section("3. TARGET COLUMN (Churn) DISTRIBUTION")
    churn_counts = df["Churn"].value_counts()
    churn_pct = df["Churn"].value_counts(normalize=True) * 100
    for label in ["No", "Yes"]:
        print(f"  Churn = {label:3s}: {int(churn_counts[label]):4d} customers ({churn_pct[label]:.2f}%)")
    print("  Note: Class imbalance exists (~73.5% No vs ~26.5% Yes). Later ML models should")
    print("        be evaluated with Precision, Recall, F1-score, and ROC-AUC, not only Accuracy.")

    print_section("4. SUMMARY STATISTICS (NUMERICAL COLUMNS)")
    num_cols = ["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]
    print(df[num_cols].describe().round(2).to_string())

    print("\nMedian values:")
    print(df[num_cols].median().round(2).to_string())

    print("\nNumerical averages grouped by Churn:")
    print(df.groupby("Churn")[["tenure", "MonthlyCharges", "TotalCharges"]].mean().round(2).to_string())

    print_section("5. CHURN RATE BY KEY CATEGORICAL COLUMNS")
    cat_cols_eda = [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
        "OnlineSecurity",
        "PaperlessBilling",
        "Partner",
        "Dependents",
        "gender",
    ]
    for col in cat_cols_eda:
        summary = (
            df.groupby(col)["Churn"]
            .agg(
                Customers="count",
                Churned=lambda s: int((s == "Yes").sum()),
                Churn_Rate_Pct=lambda s: round((s == "Yes").mean() * 100, 2),
            )
            .sort_values("Churn_Rate_Pct", ascending=False)
        )
        print(f"\n-- {col} --")
        print(summary.to_string())

    print_section("6. DATA-QUALITY CHECKS & OBSERVATIONS")
    # Check SeniorCitizen encoding
    print(f"- SeniorCitizen unique values: {sorted(df['SeniorCitizen'].unique().tolist())} (stored as integer 0/1, unlike other Yes/No text flags)")

    # Check 'No internet service' / 'No phone service'
    special_cats = {}
    for col in df.select_dtypes(include=["object", "string"]).columns:
        vals = set(df[col].dropna().unique().tolist())
        hits = sorted(v for v in vals if "No " in v and "service" in v)
        if hits:
            special_cats[col] = hits
    print("- Columns containing redundant 'No ... service' categories:")
    for col, hits in special_cats.items():
        print(f"    * {col}: {hits}")

    # Check outliers using IQR rule
    print("- Potential outlier counts (IQR 1.5x rule):")
    for col in ["tenure", "MonthlyCharges", "TotalCharges"]:
        q1 = df[col].quantile(0.25)
        q3 = df[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        outliers = int(((df[col] < lower) | (df[col] > upper)).sum())
        print(f"    * {col}: {outliers} values outside [{lower:.2f}, {upper:.2f}]")

    # Sanity check: TotalCharges vs tenure * MonthlyCharges (for tenure > 0)
    active = df[df["tenure"] > 0].copy()
    expected_tc = active["tenure"] * active["MonthlyCharges"]
    abs_diff = (active["TotalCharges"] - expected_tc).abs()
    print(
        f"- TotalCharges vs (tenure * MonthlyCharges) for tenure > 0: "
        f"median diff = {abs_diff.median():.2f}, max diff = {abs_diff.max():.2f} "
        f"(small differences are normal due to plan changes/discounts/proration)."
    )

    # ------------------------------------------------------------------
    # 7. Save cleaned dataset
    # ------------------------------------------------------------------
    print_section("7. SAVING CLEANED DATASET & CHARTS")
    df.to_csv(CLEAN_CSV, index=False)
    print(f"Saved cleaned dataset: {CLEAN_CSV}")

    # ------------------------------------------------------------------
    # 8. Generate interactive Plotly HTML charts in assets/
    # ------------------------------------------------------------------
    ASSETS_DIR.mkdir(exist_ok=True)
    saved_charts = []

    color_map = {"No": "#2E86AB", "Yes": "#E05A47"}
    template = "plotly_white"

    # Chart 1: Churn distribution
    churn_df = (
        df["Churn"]
        .value_counts()
        .reindex(["No", "Yes"])
        .reset_index()
    )
    churn_df.columns = ["Churn", "Count"]
    churn_df["Percent"] = (churn_df["Count"] / len(df) * 100).round(1)
    churn_df["Label"] = churn_df.apply(lambda r: f"{r['Count']:,} ({r['Percent']}%)", axis=1)

    fig1 = px.bar(
        churn_df,
        x="Churn",
        y="Count",
        color="Churn",
        text="Label",
        color_discrete_map=color_map,
        title="Customer Churn Distribution (Total: 7,043 Customers)",
        template=template,
    )
    fig1.update_traces(textposition="outside")
    fig1.update_layout(title_x=0.5, showlegend=False, yaxis_title="Number of Customers")
    p1 = ASSETS_DIR / "churn_distribution.html"
    fig1.write_html(p1)
    saved_charts.append(p1)

    # Chart 2: Churn rate by Contract
    def save_churn_rate_chart(col_name: str, title: str, filename: str) -> Path:
        rate_df = (
            df.groupby(col_name)["Churn"]
            .apply(lambda s: (s == "Yes").mean() * 100)
            .reset_index(name="Churn_Rate")
            .sort_values("Churn_Rate", ascending=False)
        )
        counts = df.groupby(col_name)["Churn"].count().reindex(rate_df[col_name]).values
        rate_df["Customers"] = counts
        rate_df["Label"] = rate_df["Churn_Rate"].map(lambda v: f"{v:.1f}%")

        fig = px.bar(
            rate_df,
            x=col_name,
            y="Churn_Rate",
            text="Label",
            color="Churn_Rate",
            color_continuous_scale="Reds",
            hover_data={"Customers": True, "Churn_Rate": ":.2f"},
            title=title,
            template=template,
        )
        fig.update_traces(textposition="outside")
        fig.update_layout(
            title_x=0.5,
            yaxis_title="Churn Rate (%)",
            xaxis_title=col_name,
            coloraxis_showscale=False,
        )
        out_path = ASSETS_DIR / filename
        fig.write_html(out_path)
        return out_path

    saved_charts.append(
        save_churn_rate_chart("Contract", "Churn Rate by Contract Type", "churn_by_contract.html")
    )

    # Chart 3: Churn rate by InternetService
    saved_charts.append(
        save_churn_rate_chart(
            "InternetService",
            "Churn Rate by Internet Service Type",
            "churn_by_internet_service.html",
        )
    )

    # Chart 4: Churn rate by PaymentMethod
    saved_charts.append(
        save_churn_rate_chart(
            "PaymentMethod",
            "Churn Rate by Payment Method",
            "churn_by_payment_method.html",
        )
    )

    # Chart 5: Tenure distribution by Churn
    fig5 = px.histogram(
        df,
        x="tenure",
        color="Churn",
        nbins=36,
        barmode="overlay",
        opacity=0.72,
        color_discrete_map=color_map,
        title="Customer Tenure Distribution by Churn Status",
        labels={"tenure": "Tenure (Months)"},
        template=template,
    )
    fig5.update_layout(title_x=0.5, yaxis_title="Number of Customers")
    p5 = ASSETS_DIR / "tenure_distribution_by_churn.html"
    fig5.write_html(p5)
    saved_charts.append(p5)

    # Chart 6: MonthlyCharges by Churn
    fig6 = px.box(
        df,
        x="Churn",
        y="MonthlyCharges",
        color="Churn",
        color_discrete_map=color_map,
        title="Monthly Charges Distribution by Churn Status",
        labels={"MonthlyCharges": "Monthly Charges ($)"},
        template=template,
    )
    fig6.update_layout(title_x=0.5, showlegend=False)
    p6 = ASSETS_DIR / "monthly_charges_by_churn.html"
    fig6.write_html(p6)
    saved_charts.append(p6)

    # Chart 7: Correlation heatmap (using temporary numeric churn flag ONLY here)
    corr_df = df[["SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"]].copy()
    corr_df["Churn_Flag"] = (df["Churn"] == "Yes").astype(int)
    corr_matrix = corr_df.corr().round(2)

    fig7 = go.Figure(
        data=go.Heatmap(
            z=corr_matrix.values,
            x=corr_matrix.columns.tolist(),
            y=corr_matrix.index.tolist(),
            zmin=-1,
            zmax=1,
            colorscale="RdBu_r",
            text=corr_matrix.values,
            texttemplate="%{text:.2f}",
            hovertemplate="%{x} vs %{y}: %{z:.2f}<extra></extra>",
        )
    )
    fig7.update_layout(
        title="Correlation Heatmap (Numeric Features + Temporary Churn_Flag)",
        title_x=0.5,
        template=template,
        yaxis_autorange="reversed",
    )
    p7 = ASSETS_DIR / "correlation_heatmap.html"
    fig7.write_html(p7)
    saved_charts.append(p7)

    print(f"Saved {len(saved_charts)} interactive Plotly HTML charts in {ASSETS_DIR}:")
    for path in saved_charts:
        print(f"  - {path.relative_to(BASE_DIR)} ({path.stat().st_size:,} bytes)")

    # ------------------------------------------------------------------
    # 9. Verify saved cleaned dataset & charts independently from disk
    # ------------------------------------------------------------------
    print_section("8. INDEPENDENT VERIFICATION (DATASET & CHARTS)")
    verify_raw_df = pd.read_csv(RAW_CSV)
    verify_df = pd.read_csv(CLEAN_CSV)

    raw_dup_full = int(verify_raw_df.duplicated().sum())
    raw_dup_cid = int(verify_raw_df["customerID"].duplicated().sum())
    feature_dup_extra = int(verify_df.duplicated(keep="first").sum())
    feature_dup_total = int(verify_df.duplicated(keep=False).sum())
    tenure_zero_tc = verify_df.loc[verify_df["tenure"] == 0, "TotalCharges"]
    tenure_zero_ok = len(tenure_zero_tc) == 11 and bool((tenure_zero_tc == 0.0).all())

    # Validate each Plotly HTML chart contains real Plotly chart content
    expected_titles = {
        "churn_distribution.html": "Customer Churn Distribution",
        "churn_by_contract.html": "Churn Rate by Contract Type",
        "churn_by_internet_service.html": "Churn Rate by Internet Service Type",
        "churn_by_payment_method.html": "Churn Rate by Payment Method",
        "tenure_distribution_by_churn.html": "Customer Tenure Distribution by Churn Status",
        "monthly_charges_by_churn.html": "Monthly Charges Distribution by Churn Status",
        "correlation_heatmap.html": "Correlation Heatmap",
    }

    chart_results = []
    for path in saved_charts:
        exists = path.exists()
        size = path.stat().st_size if exists else 0
        valid_content = False
        detail_msg = "missing"
        if exists and size > 0:
            html_text = path.read_text(encoding="utf-8", errors="ignore")
            has_html = "<html" in html_text.lower() and "</html>" in html_text.lower()
            has_newplot = "Plotly.newPlot(" in html_text
            has_title = expected_titles.get(path.name, "") in html_text
            has_data_key = '"type":' in html_text or "'type':" in html_text
            valid_content = has_html and has_newplot and has_title and has_data_key
            detail_msg = (
                f"{size:,} bytes | html={has_html}, Plotly.newPlot={has_newplot}, "
                f"title={has_title}, trace_type={has_data_key}"
            )
        chart_results.append((path.name, exists and size > 0, valid_content, detail_msg))

    all_charts_exist = all(r[1] for r in chart_results) and len(chart_results) == 7
    all_charts_valid = all(r[2] for r in chart_results) and len(chart_results) == 7

    checks = [
        ("Raw dataset has 0 duplicate full rows", raw_dup_full == 0, f"got {raw_dup_full}"),
        ("Raw dataset has 0 duplicate customerIDs", raw_dup_cid == 0, f"got {raw_dup_cid}"),
        (
            "Identical feature rows after dropping customerID (reported, NOT dropped)",
            feature_dup_extra == 22,
            f"extra_duplicates={feature_dup_extra}, total_rows_in_matching_groups={feature_dup_total} (distinct customers, tenure=1)",
        ),
        ("Cleaned CSV shape is 7043 x 20 (all records kept)", verify_df.shape == (EXPECTED_ROWS, EXPECTED_CLEAN_COLS), f"got {verify_df.shape}"),
        ("customerID removed from cleaned CSV", "customerID" not in verify_df.columns, "customerID present" if "customerID" in verify_df.columns else "ok"),
        ("TotalCharges is numeric (float64)", pd.api.types.is_float_dtype(verify_df["TotalCharges"]), f"got {verify_df['TotalCharges'].dtype}"),
        ("All 11 tenure=0 rows have TotalCharges=0.0", tenure_zero_ok, f"count={len(tenure_zero_tc)}, unique={sorted(tenure_zero_tc.unique().tolist())}"),
        ("Zero missing values (NaN) in cleaned CSV", int(verify_df.isna().sum().sum()) == 0, f"got {int(verify_df.isna().sum().sum())}"),
        ("Churn kept as Yes/No only", set(verify_df["Churn"].unique().tolist()) == {"No", "Yes"}, f"got {sorted(verify_df['Churn'].unique().tolist())}"),
        (
            "Churn counts match (5174 No, 1869 Yes)",
            int((verify_df["Churn"] == "No").sum()) == EXPECTED_CHURN_NO
            and int((verify_df["Churn"] == "Yes").sum()) == EXPECTED_CHURN_YES,
            f"got No={int((verify_df['Churn'] == 'No').sum())}, Yes={int((verify_df['Churn'] == 'Yes').sum())}",
        ),
        ("No temporary Churn_Flag saved in cleaned CSV", "Churn_Flag" not in verify_df.columns, "Churn_Flag found" if "Churn_Flag" in verify_df.columns else "ok"),
        ("All 7 HTML chart files exist and are non-empty", all_charts_exist, f"{sum(r[1] for r in chart_results)}/7 exist & non-empty"),
        ("All 7 HTML files contain valid Plotly chart content", all_charts_valid, f"{sum(r[2] for r in chart_results)}/7 valid"),
    ]

    all_passed = True
    for name, passed, detail in checks:
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name} ({detail})")
        if not passed:
            all_passed = False

    print("\nChart content inspection details:")
    for fname, exists_ok, valid_ok, detail_msg in chart_results:
        status = "PASS" if (exists_ok and valid_ok) else "FAIL"
        print(f"  [{status}] assets/{fname}: {detail_msg}")

    if not all_passed:
        print("\nVERIFICATION FAILED: One or more checks did not pass. Stopping.")
        return 2

    print("\nALL 13 VERIFICATION CHECKS PASSED SUCCESSFULLY!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
