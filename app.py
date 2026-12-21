"""
CHURNGUARD AI - Customer Churn Prediction & Retention Intelligence System
Step 4: Interactive Dark-Themed Streamlit Dashboard

How to run:
    .\\.venv\\Scripts\\python.exe -m streamlit run app.py

This app:
- Loads the cleaned dataset (cleaned_telco_churn.csv) for real analytics.
- Loads the saved Scikit-learn pipeline (models/churn_model.joblib) using joblib.
  It NEVER retrains the model inside the app.
- Loads genuine saved evaluation metrics from models/model_metrics.json.
- Reuses saved Plotly evaluation charts from assets/ (restyled for dark mode).
"""

from datetime import datetime
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import streamlit.components.v1 as components


# ---------------------------------------------------------------------------
# Project paths (relative to this file so the app works from any folder)
# ---------------------------------------------------------------------------
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "cleaned_telco_churn.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.joblib"
METRICS_PATH = BASE_DIR / "models" / "model_metrics.json"
CM_CHART_PATH = BASE_DIR / "assets" / "confusion_matrix_comparison.html"
ROC_CHART_PATH = BASE_DIR / "assets" / "roc_curve_comparison.html"

# ---------------------------------------------------------------------------
# Color palette & documented risk thresholds
# ---------------------------------------------------------------------------
BG_DARK = "#0B1220"
CARD_BG = "#131D31"
BORDER_COLOR = "#24324D"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#38BDF8"
COLOR_SAFE = "#22C55E"     # Retained / Low Risk
COLOR_WARN = "#F59E0B"     # Medium Risk
COLOR_DANGER = "#EF4444"   # Churned / High Risk

# Clearly documented probability thresholds for risk classification
LOW_RISK_MAX = 0.30        # 0% to <30%  -> Low Risk
MEDIUM_RISK_MAX = 0.60     # 30% to <60% -> Medium Risk
                           # >=60%       -> High Risk

INTERNET_ADDON_COLS = [
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
]

FRIENDLY_LABELS = {
    "gender": "Gender",
    "SeniorCitizen": "Senior Citizen",
    "Partner": "Has Partner",
    "Dependents": "Has Dependents",
    "tenure": "Tenure (Months)",
    "PhoneService": "Phone Service",
    "MultipleLines": "Multiple Lines",
    "InternetService": "Internet Service",
    "OnlineSecurity": "Online Security",
    "OnlineBackup": "Online Backup",
    "DeviceProtection": "Device Protection",
    "TechSupport": "Tech Support",
    "StreamingTV": "Streaming TV",
    "StreamingMovies": "Streaming Movies",
    "Contract": "Contract Type",
    "PaperlessBilling": "Paperless Billing",
    "PaymentMethod": "Payment Method",
    "MonthlyCharges": "Monthly Charges ($)",
    "TotalCharges": "Total Charges ($)",
}


# ---------------------------------------------------------------------------
# Cached loaders (run once per session for speed)
# ---------------------------------------------------------------------------
@st.cache_data
def load_dataset(path: str = str(DATA_PATH)) -> pd.DataFrame:
    """Load the cleaned Telco Churn dataset from disk (read-only)."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Cleaned dataset not found at '{file_path}'. "
            "Please make sure Step 2 created cleaned_telco_churn.csv."
        )
    df = pd.read_csv(file_path)
    required = {"Churn", "Contract", "InternetService", "PaymentMethod", "tenure", "MonthlyCharges", "TotalCharges"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Cleaned dataset is missing required columns: {sorted(missing)}")
    return df


@st.cache_data
def load_metrics(path: str = str(METRICS_PATH)) -> dict:
    """Load saved evaluation metrics and feature metadata from JSON."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Metrics file not found at '{file_path}'. "
            "Please run Step 3 (train_models.py) first."
        )
    data = json.loads(file_path.read_text(encoding="utf-8"))
    for key in ("models", "selected_model", "feature_columns", "category_options", "numeric_ranges", "split"):
        if key not in data:
            raise ValueError(f"Metrics file is missing expected key: '{key}'")
    return data


@st.cache_resource
def load_model(path: str = str(MODEL_PATH)):
    """Load the saved preprocessing + Logistic Regression pipeline via joblib."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(
            f"Trained model file not found at '{file_path}'. "
            "Please run Step 3 (train_models.py) first."
        )
    return joblib.load(file_path)


# ---------------------------------------------------------------------------
# Pure helper functions (easy to understand and test independently)
# ---------------------------------------------------------------------------
def classify_risk(churn_probability: float) -> tuple[str, str, str]:
    """
    Map a churn probability (0.0 to 1.0) into Low / Medium / High risk.

    Thresholds:
      - Low Risk:    prob < 0.30 (0% to <30%)
      - Medium Risk: 0.30 <= prob < 0.60 (30% to <60%)
      - High Risk:   prob >= 0.60 (60% to 100%)
    """
    if churn_probability < LOW_RISK_MAX:
        return "Low Risk", COLOR_SAFE, "Customer shows relatively low estimated likelihood of leaving."
    if churn_probability < MEDIUM_RISK_MAX:
        return "Medium Risk", COLOR_WARN, "Customer shows moderate churn signals; proactive follow-up may help."
    return "High Risk", COLOR_DANGER, "Customer shows strong churn signals; prioritize retention review."


def validate_customer_input(
    customer: dict,
    feature_columns: list[str],
    category_options: dict[str, list[str]],
) -> tuple[bool, list[str], list[str]]:
    """
    Validate user-entered customer details before sending them to the ML model.
    Returns: (is_valid, error_messages, warning_messages)
    """
    errors: list[str] = []
    warnings: list[str] = []

    # 1. Check all required columns exist
    missing_cols = [col for col in feature_columns if col not in customer]
    if missing_cols:
        errors.append(f"Missing required customer fields: {', '.join(missing_cols)}.")
        return False, errors, warnings

    # 2. Check categorical values match what the model expects
    for col, allowed_values in category_options.items():
        val = customer.get(col)
        if val not in allowed_values:
            errors.append(f"Invalid value '{val}' for {FRIENDLY_LABELS.get(col, col)}. Allowed: {allowed_values}.")

    # 3. Check numeric fields are valid non-negative numbers
    if customer["SeniorCitizen"] not in (0, 1):
        errors.append("Senior Citizen must be 0 (No) or 1 (Yes).")

    for col in ("tenure", "MonthlyCharges", "TotalCharges"):
        val = customer[col]
        if val is None or not np.isfinite(float(val)):
            errors.append(f"{FRIENDLY_LABELS.get(col, col)} must be a valid number.")
        elif float(val) < 0:
            errors.append(f"{FRIENDLY_LABELS.get(col, col)} cannot be negative.")

    # 4. Check logical service combinations
    if customer.get("PhoneService") == "No" and customer.get("MultipleLines") != "No phone service":
        errors.append("When Phone Service is 'No', Multiple Lines must be 'No phone service'.")
    if customer.get("PhoneService") == "Yes" and customer.get("MultipleLines") == "No phone service":
        errors.append("When Phone Service is 'Yes', Multiple Lines cannot be 'No phone service'.")

    if customer.get("InternetService") == "No":
        for col in INTERNET_ADDON_COLS:
            if customer.get(col) != "No internet service":
                errors.append(f"When Internet Service is 'No', {FRIENDLY_LABELS.get(col, col)} must be 'No internet service'.")
    else:
        for col in INTERNET_ADDON_COLS:
            if customer.get(col) == "No internet service":
                errors.append(f"When Internet Service is '{customer.get('InternetService')}', {FRIENDLY_LABELS.get(col, col)} cannot be 'No internet service'.")

    # 5. Gentle warnings for unusual (but allowed) numeric values
    if not errors:
        tenure = float(customer["tenure"])
        monthly = float(customer["MonthlyCharges"])
        total = float(customer["TotalCharges"])

        if tenure == 0 and total > 0:
            warnings.append("Tenure is 0 months, so Total Charges is usually 0.00 unless there is a one-time setup fee.")
        if tenure > 0 and monthly > 0:
            expected = tenure * monthly
            if total > expected * 1.5 + 100 or (tenure >= 3 and total < expected * 0.4):
                warnings.append(
                    f"Total Charges (${total:,.2f}) differs noticeably from Tenure × Monthly Charges "
                    f"(${expected:,.2f}). Double-check if that matches the customer's billing history."
                )
        if monthly > 150:
            warnings.append(
                f"Monthly Charges (${monthly:,.2f}) is above the training dataset maximum ($118.75). "
                "Predictions outside the training range may be less reliable."
            )
        if tenure > 72:
            warnings.append(
                f"Tenure ({int(tenure)} months) is above the training dataset maximum (72 months). "
                "Predictions outside the training range may be less reliable."
            )

    return len(errors) == 0, errors, warnings


def generate_recommendations(customer: dict, churn_prob: float, risk_label: str) -> list[tuple[str, str]]:
    """
    Generate general, sensible retention suggestions based on customer attributes
    and risk tier. These are informational suggestions — NOT guarantees.
    Returns a list of (topic, recommendation_text) tuples.
    """
    recs: list[tuple[str, str]] = []

    if customer.get("Contract") == "Month-to-month":
        recs.append((
            "Contract Flexibility",
            "Consider offering a discounted 1-year or 2-year plan with clear savings, since month-to-month customers show the highest churn rate in the dataset."
        ))

    if customer.get("PaymentMethod") == "Electronic check":
        recs.append((
            "Payment Convenience",
            "Invite the customer to switch to automatic bank transfer or credit card billing (possibly with a small bill credit) to reduce payment friction."
        ))

    if customer.get("InternetService") == "Fiber optic":
        if customer.get("TechSupport") == "No" or customer.get("OnlineSecurity") == "No":
            recs.append((
                "Value-Add Support Bundle",
                "Fiber optic customers without Tech Support or Online Security churn more frequently in historical data. Consider a trial bundle of security or priority support."
            ))
        else:
            recs.append((
                "Service Quality Check",
                "Run a quick check-in on fiber internet speed, reliability, and billing satisfaction to catch service issues early."
            ))

    if float(customer.get("tenure", 0)) <= 12:
        recs.append((
            "Early-Tenure Onboarding",
            "New customers (12 months or fewer) leave more often. Schedule a welcome check-in call or share a quick guide covering plan benefits."
        ))

    if float(customer.get("MonthlyCharges", 0)) >= 75:
        recs.append((
            "Pricing & Plan Fit Review",
            "Monthly charges are relatively high. Review whether the customer is using all paid add-ons and suggest a better-value plan if appropriate."
        ))

    if customer.get("InternetService") != "No" and customer.get("OnlineBackup") == "No" and customer.get("DeviceProtection") == "No":
        recs.append((
            "Account Stickiness",
            "Offer information on optional protection or backup services if they fit the customer's needs — bundled services are associated with lower churn."
        ))

    if customer.get("PaperlessBilling") == "Yes" and risk_label in ("Medium Risk", "High Risk"):
        recs.append((
            "Billing Transparency",
            "Send a concise monthly bill summary explaining charges clearly so unexpected fees do not trigger cancellation."
        ))

    if risk_label == "High Risk":
        recs.insert(0, (
            "Priority Outreach",
            "Flag this account for timely human follow-up (e.g., retention specialist call or targeted survey) to understand the customer's specific concerns."
        ))
    elif risk_label == "Medium Risk":
        recs.insert(0, (
            "Proactive Check-In",
            "Consider a light-touch satisfaction email or short feedback survey before the next billing cycle."
        ))
    elif not recs:
        recs.append((
            "Maintain Engagement",
            "Risk appears low based on historical patterns. Keep delivering reliable service and send occasional loyalty appreciation updates."
        ))

    return recs


def load_plotly_figure_from_html(html_path: Path) -> go.Figure | None:
    """
    Extract the saved Plotly figure JSON from an existing HTML file in assets/
    and return a dark-themed go.Figure (without modifying the HTML file on disk).
    """
    if not html_path.exists():
        return None

    text = html_path.read_text(encoding="utf-8", errors="ignore")
    marker = "Plotly.newPlot("
    idx = text.find(marker)
    if idx == -1:
        return None

    decoder = json.JSONDecoder()
    try:
        s = text[idx + len(marker) :].lstrip()
        _, end1 = decoder.raw_decode(s)
        s2 = s[end1:].lstrip().lstrip(",").lstrip()
        traces, end2 = decoder.raw_decode(s2)
        s3 = s2[end2:].lstrip().lstrip(",").lstrip()
        layout, _ = decoder.raw_decode(s3)
        fig = go.Figure(data=traces, layout=layout)
    except Exception:
        return None

    # Restyle cleanly for the dark dashboard while preserving all exact saved data
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,29,49,0.55)",
        font=dict(color=TEXT_PRIMARY),
        title_font=dict(color=TEXT_PRIMARY),
    )
    if fig.layout.annotations:
        for ann in fig.layout.annotations:
            ann.font = dict(color=TEXT_PRIMARY, size=ann.font.size or 14)

    fig.update_xaxes(gridcolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED), title_font=dict(color=TEXT_PRIMARY))
    fig.update_yaxes(gridcolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED), title_font=dict(color=TEXT_PRIMARY))
    return fig


def apply_dark_chart_style(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply consistent dark-theme styling to any Plotly chart built in app.py."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(19,29,49,0.55)",
        font=dict(color=TEXT_PRIMARY, family="sans-serif"),
        title=dict(font=dict(size=16, color=TEXT_PRIMARY)),
        margin=dict(l=20, r=20, t=54, b=24),
        height=height,
    )
    fig.update_xaxes(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED))
    fig.update_yaxes(gridcolor=BORDER_COLOR, zerolinecolor=BORDER_COLOR, tickfont=dict(color=TEXT_MUTED))
    return fig


def records_to_csv_bytes(records: list[dict]) -> bytes:
    """Serialize one or more prediction result dictionaries to UTF-8 CSV bytes."""
    return pd.DataFrame(records).to_csv(index=False).encode("utf-8")


# ---------------------------------------------------------------------------
# Custom CSS for clean dark-mode cards, badges, and responsive spacing
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        f"""
        <style>
            .block-container {{
                padding-top: 1.5rem;
                padding-bottom: 2.5rem;
            }}
            .cg-hero {{
                background: linear-gradient(135deg, #10203A 0%, #131D31 65%, #0F2A3E 100%);
                border: 1px solid {BORDER_COLOR};
                border-radius: 14px;
                padding: 1.35rem 1.6rem;
                margin-bottom: 1.25rem;
            }}
            .cg-hero h1 {{
                margin: 0;
                font-size: 1.9rem;
                color: {TEXT_PRIMARY};
                letter-spacing: 0.02em;
            }}
            .cg-hero p {{
                margin: 0.35rem 0 0 0;
                color: {TEXT_MUTED};
                font-size: 0.98rem;
            }}
            .cg-kpi {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 12px;
                padding: 1.05rem 1.15rem;
                margin-bottom: 0.6rem;
            }}
            .cg-kpi-label {{
                color: {TEXT_MUTED};
                font-size: 0.82rem;
                text-transform: uppercase;
                letter-spacing: 0.06em;
                margin-bottom: 0.35rem;
            }}
            .cg-kpi-value {{
                color: {TEXT_PRIMARY};
                font-size: 1.85rem;
                font-weight: 700;
                line-height: 1.15;
            }}
            .cg-kpi-sub {{
                color: {TEXT_MUTED};
                font-size: 0.82rem;
                margin-top: 0.3rem;
            }}
            .cg-card {{
                background-color: {CARD_BG};
                border: 1px solid {BORDER_COLOR};
                border-radius: 12px;
                padding: 1rem 1.2rem;
                margin-bottom: 0.85rem;
            }}
            .cg-badge {{
                display: inline-block;
                padding: 0.28rem 0.78rem;
                border-radius: 999px;
                font-weight: 700;
                font-size: 0.88rem;
                letter-spacing: 0.03em;
            }}
            .cg-rec-item {{
                background-color: {CARD_BG};
                border-left: 4px solid {ACCENT_CYAN};
                border-top: 1px solid {BORDER_COLOR};
                border-right: 1px solid {BORDER_COLOR};
                border-bottom: 1px solid {BORDER_COLOR};
                border-radius: 8px;
                padding: 0.75rem 1rem;
                margin-bottom: 0.6rem;
            }}
            .cg-rec-title {{
                color: {TEXT_PRIMARY};
                font-weight: 600;
                font-size: 0.95rem;
                margin-bottom: 0.2rem;
            }}
            .cg-rec-body {{
                color: {TEXT_MUTED};
                font-size: 0.88rem;
                margin: 0;
            }}
            .cg-muted {{
                color: {TEXT_MUTED};
                font-size: 0.86rem;
            }}
            .stSidebar [data-testid="stSidebarContent"] {{
                border-right: 1px solid {BORDER_COLOR};
            }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, subtitle: str = "", accent_color: str = ACCENT_CYAN) -> None:
    """Render a styled dark KPI card."""
    st.markdown(
        f"""
        <div class="cg-kpi" style="border-top: 3px solid {accent_color};">
            <div class="cg-kpi-label">{label}</div>
            <div class="cg-kpi-value">{value}</div>
            <div class="cg-kpi-sub">{subtitle}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Page 1: Executive Overview
# ---------------------------------------------------------------------------
def render_executive_overview(df: pd.DataFrame, metrics: dict) -> None:
    st.markdown(
        """
        <div class="cg-hero">
            <h1>Executive Overview</h1>
            <p>High-level snapshot of customer retention, churn patterns, and active ML model status from the cleaned Telco dataset.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    total_customers = len(df)
    churned = int((df["Churn"] == "Yes").sum())
    retained = int((df["Churn"] == "No").sum())
    churn_rate = (churned / total_customers * 100) if total_customers else 0.0
    retained_rate = (retained / total_customers * 100) if total_customers else 0.0

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        render_kpi_card("Total Customers", f"{total_customers:,}", "Cleaned dataset records", ACCENT_CYAN)
    with col2:
        render_kpi_card("Churned Customers", f"{churned:,}", "Churn = Yes", COLOR_DANGER)
    with col3:
        render_kpi_card("Churn Rate", f"{churn_rate:.2f}%", "Share of customers who left", COLOR_WARN)
    with col4:
        render_kpi_card("Retained Customers", f"{retained:,}", f"{retained_rate:.2f}% stayed (Churn = No)", COLOR_SAFE)

    left, right = st.columns([1.05, 1.25])

    with left:
        churn_counts = (
            df["Churn"]
            .value_counts()
            .reindex(["No", "Yes"], fill_value=0)
            .reset_index()
        )
        churn_counts.columns = ["Status", "Customers"]
        churn_counts["Label"] = churn_counts["Status"].map({"No": "Retained (No)", "Yes": "Churned (Yes)"})

        fig = px.pie(
            churn_counts,
            names="Label",
            values="Customers",
            hole=0.58,
            color="Status",
            color_discrete_map={"No": COLOR_SAFE, "Yes": COLOR_DANGER},
            title="Overall Retention vs. Churn Split",
        )
        fig.update_traces(textinfo="percent+value", textfont_color=TEXT_PRIMARY)
        apply_dark_chart_style(fig, height=340)
        fig.update_layout(legend=dict(orientation="h", y=-0.1, x=0.15))
        st.plotly_chart(fig, width="stretch", theme=None)

    with right:
        # Compute real highlights directly from the cleaned CSV
        top_contract = df.groupby("Contract")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
        top_internet = df.groupby("InternetService")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
        top_payment = df.groupby("PaymentMethod")["Churn"].apply(lambda s: (s == "Yes").mean() * 100).sort_values(ascending=False)
        avg_tenure_yes = df.loc[df["Churn"] == "Yes", "tenure"].mean()
        avg_tenure_no = df.loc[df["Churn"] == "No", "tenure"].mean()
        avg_mc_yes = df.loc[df["Churn"] == "Yes", "MonthlyCharges"].mean()
        avg_mc_no = df.loc[df["Churn"] == "No", "MonthlyCharges"].mean()

        winner = metrics["selected_model"]
        winner_auc = metrics["models"][winner]["roc_auc"]
        winner_f1 = metrics["models"][winner]["f1_score"]

        st.markdown(
            f"""
            <div class="cg-card">
                <h4 style="margin-top:0; color:{TEXT_PRIMARY};">Key Findings from the Real Dataset</h4>
                <ul style="color:{TEXT_MUTED}; line-height:1.7; padding-left:1.2rem; margin-bottom:0;">
                    <li><strong style="color:{TEXT_PRIMARY};">Highest-churn Contract:</strong> {top_contract.index[0]} ({top_contract.iloc[0]:.1f}% churn)</li>
                    <li><strong style="color:{TEXT_PRIMARY};">Highest-churn Internet:</strong> {top_internet.index[0]} ({top_internet.iloc[0]:.1f}% churn)</li>
                    <li><strong style="color:{TEXT_PRIMARY};">Highest-churn Payment:</strong> {top_payment.index[0]} ({top_payment.iloc[0]:.1f}% churn)</li>
                    <li><strong style="color:{TEXT_PRIMARY};">Average Tenure:</strong> {avg_tenure_yes:.1f} months (churned) vs. {avg_tenure_no:.1f} months (retained)</li>
                    <li><strong style="color:{TEXT_PRIMARY};">Average Monthly Charges:</strong> ${avg_mc_yes:.2f} (churned) vs. ${avg_mc_no:.2f} (retained)</li>
                </ul>
            </div>
            <div class="cg-card" style="border-left: 4px solid {ACCENT_CYAN};">
                <div style="color:{TEXT_PRIMARY}; font-weight:600; margin-bottom:0.25rem;">
                    Active Prediction Model: {winner}
                </div>
                <div style="color:{TEXT_MUTED}; font-size:0.9rem;">
                    Loaded from <code>{metrics.get('model_file', 'models/churn_model.joblib')}</code> &nbsp;|&nbsp;
                    Test ROC-AUC: <strong style="color:{ACCENT_CYAN};">{winner_auc:.4f}</strong> &nbsp;|&nbsp;
                    Test F1-score: <strong style="color:{ACCENT_CYAN};">{winner_f1:.4f}</strong>
                </div>
                <div style="color:{TEXT_MUTED}; font-size:0.82rem; margin-top:0.35rem;">
                    Probabilistic ML predictions support decision-making — they are not 100% guarantees.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.subheader("Dataset Preview (First 10 Real Records)")
    st.caption(f"Source: cleaned_telco_churn.csv ({len(df):,} rows × {df.shape[1]} columns; customerID excluded for ML).")
    st.dataframe(df.head(10), width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# Page 2: Churn Analytics
# ---------------------------------------------------------------------------
def render_churn_analytics(df: pd.DataFrame) -> None:
    st.markdown(
        """
        <div class="cg-hero">
            <h1>Churn Analytics</h1>
            <p>Explore how churn varies across contracts, internet services, payment methods, tenure, and monthly charges.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.expander("Filter Dataset View", expanded=True):
        f1, f2, f3 = st.columns(3)
        contract_opts = sorted(df["Contract"].unique().tolist())
        internet_opts = sorted(df["InternetService"].unique().tolist())
        payment_opts = sorted(df["PaymentMethod"].unique().tolist())

        with f1:
            sel_contract = st.multiselect("Contract Type", contract_opts, default=contract_opts)
        with f2:
            sel_internet = st.multiselect("Internet Service", internet_opts, default=internet_opts)
        with f3:
            sel_payment = st.multiselect("Payment Method", payment_opts, default=payment_opts)

    filtered = df[
        df["Contract"].isin(sel_contract)
        & df["InternetService"].isin(sel_internet)
        & df["PaymentMethod"].isin(sel_payment)
    ].copy()

    if filtered.empty:
        st.warning("No customers match your current filter selection. Please select at least one option in each filter.")
        return

    filt_rate = (filtered["Churn"] == "Yes").mean() * 100
    st.caption(
        f"Showing **{len(filtered):,}** of **{len(df):,}** customers "
        f"| Filtered churn rate: **{filt_rate:.2f}%** "
        f"({int((filtered['Churn'] == 'Yes').sum()):,} churned, {int((filtered['Churn'] == 'No').sum()):,} retained)."
    )

    def build_rate_bar(col_name: str, title: str, color_seq: str) -> go.Figure:
        rate_df = (
            filtered.groupby(col_name)["Churn"]
            .agg(
                Customers="count",
                Churned=lambda s: int((s == "Yes").sum()),
                Churn_Rate=lambda s: (s == "Yes").mean() * 100,
            )
            .reset_index()
            .sort_values("Churn_Rate", ascending=False)
        )
        rate_df["Label"] = rate_df["Churn_Rate"].map(lambda v: f"{v:.1f}%")
        fig = px.bar(
            rate_df,
            x=col_name,
            y="Churn_Rate",
            text="Label",
            color="Churn_Rate",
            color_continuous_scale=color_seq,
            hover_data={"Customers": True, "Churned": True, "Churn_Rate": ":.2f"},
            title=title,
            labels={"Churn_Rate": "Churn Rate (%)", col_name: FRIENDLY_LABELS.get(col_name, col_name)},
        )
        fig.update_traces(textposition="outside", textfont_color=TEXT_PRIMARY)
        fig.update_layout(coloraxis_showscale=False, yaxis_range=[0, max(rate_df["Churn_Rate"].max() * 1.22, 10)])
        return apply_dark_chart_style(fig, height=360)

    r1_col1, r1_col2 = st.columns(2)
    with r1_col1:
        dist_df = (
            filtered["Churn"]
            .value_counts()
            .reindex(["No", "Yes"], fill_value=0)
            .reset_index()
        )
        dist_df.columns = ["Churn", "Count"]
        dist_df["Pct"] = (dist_df["Count"] / len(filtered) * 100).round(1)
        dist_df["Label"] = dist_df.apply(lambda r: f"{int(r['Count']):,} ({r['Pct']}%)", axis=1)

        fig_dist = px.bar(
            dist_df,
            x="Churn",
            y="Count",
            text="Label",
            color="Churn",
            color_discrete_map={"No": COLOR_SAFE, "Yes": COLOR_DANGER},
            title="Churn Distribution (Filtered Customers)",
            labels={"Churn": "Churn Status", "Count": "Number of Customers"},
        )
        fig_dist.update_traces(textposition="outside", textfont_color=TEXT_PRIMARY)
        fig_dist.update_layout(showlegend=False, yaxis_range=[0, max(dist_df["Count"].max() * 1.2, 5)])
        apply_dark_chart_style(fig_dist, height=360)
        st.plotly_chart(fig_dist, width="stretch", theme=None)

    with r1_col2:
        st.plotly_chart(
            build_rate_bar("Contract", "Churn Rate by Contract Type", "YlOrRd"),
            width="stretch",
            theme=None,
        )

    r2_col1, r2_col2 = st.columns(2)
    with r2_col1:
        st.plotly_chart(
            build_rate_bar("InternetService", "Churn Rate by Internet Service", "OrRd"),
            width="stretch",
            theme=None,
        )
    with r2_col2:
        st.plotly_chart(
            build_rate_bar("PaymentMethod", "Churn Rate by Payment Method", "Reds"),
            width="stretch",
            theme=None,
        )

    st.subheader("Customer Tenure & Charges Comparison")
    tab_tenure, tab_charges = st.tabs(["Tenure Distribution", "Monthly Charges Spread"])

    with tab_tenure:
        fig_tenure = px.histogram(
            filtered,
            x="tenure",
            color="Churn",
            nbins=36,
            barmode="overlay",
            opacity=0.72,
            color_discrete_map={"No": COLOR_SAFE, "Yes": COLOR_DANGER},
            title="Customer Tenure Distribution by Churn Status",
            labels={"tenure": "Tenure (Months)"},
        )
        fig_tenure.update_layout(yaxis_title="Number of Customers")
        apply_dark_chart_style(fig_tenure, height=360)
        st.plotly_chart(fig_tenure, width="stretch", theme=None)

    with tab_charges:
        fig_mc = px.box(
            filtered,
            x="Churn",
            y="MonthlyCharges",
            color="Churn",
            color_discrete_map={"No": COLOR_SAFE, "Yes": COLOR_DANGER},
            title="Monthly Charges Distribution by Churn Status",
            labels={"MonthlyCharges": "Monthly Charges ($)", "Churn": "Churn Status"},
        )
        fig_mc.update_layout(showlegend=False)
        apply_dark_chart_style(fig_mc, height=360)
        st.plotly_chart(fig_mc, width="stretch", theme=None)


# ---------------------------------------------------------------------------
# Page 3: Customer Prediction, Risk Classification & Retention Intelligence
# ---------------------------------------------------------------------------
def render_prediction_page(model, metrics: dict) -> None:
    st.markdown(
        """
        <div class="cg-hero">
            <h1>Customer Prediction &amp; Retention Intelligence</h1>
            <p>Enter a customer's profile to estimate churn probability, risk level, and general retention ideas using the saved Logistic Regression pipeline.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    feature_columns = metrics["feature_columns"]
    cat_opts = metrics["category_options"]
    num_ranges = metrics["numeric_ranges"]

    # Documented thresholds shown clearly upfront
    t1, t2, t3 = st.columns(3)
    with t1:
        render_kpi_card("Low Risk Threshold", "< 30%", "Estimated churn probability below 0.30", COLOR_SAFE)
    with t2:
        render_kpi_card("Medium Risk Threshold", "30% – < 60%", "Estimated churn probability 0.30 to 0.599", COLOR_WARN)
    with t3:
        render_kpi_card("High Risk Threshold", "≥ 60%", "Estimated churn probability 0.60 or higher", COLOR_DANGER)

    st.caption(
        "Risk tiers are decision-support bands built on top of the model's churn probability. "
        "Note: the model's default binary classification cutoff is 50% (0.50)."
    )

    # Keep PhoneService and InternetService OUTSIDE st.form so dependent add-on
    # dropdowns automatically show only valid combinations from model_metrics.json!
    st.subheader("1. Core Service Selection")
    s1, s2 = st.columns(2)
    with s1:
        phone_service = st.selectbox(
            FRIENDLY_LABELS["PhoneService"],
            options=cat_opts["PhoneService"],
            index=cat_opts["PhoneService"].index("Yes") if "Yes" in cat_opts["PhoneService"] else 0,
            help="Selecting 'No' automatically sets Multiple Lines to 'No phone service'.",
        )
    with s2:
        internet_service = st.selectbox(
            FRIENDLY_LABELS["InternetService"],
            options=cat_opts["InternetService"],
            index=cat_opts["InternetService"].index("Fiber optic") if "Fiber optic" in cat_opts["InternetService"] else 0,
            help="Selecting 'No' automatically sets all 6 internet add-ons to 'No internet service'.",
        )

    # Filter dependent service options directly from model_metrics.json
    if phone_service == "No":
        multiple_lines_opts = ["No phone service"]
    else:
        multiple_lines_opts = [v for v in cat_opts["MultipleLines"] if v != "No phone service"]

    if internet_service == "No":
        addon_opts = {col: ["No internet service"] for col in INTERNET_ADDON_COLS}
    else:
        addon_opts = {col: [v for v in cat_opts[col] if v != "No internet service"] for col in INTERNET_ADDON_COLS}

    with st.form("prediction_form"):
        st.subheader("2. Customer Profile & Account Details")
        c1, c2, c3 = st.columns(3)

        with c1:
            st.markdown(f"**Customer Profile**")
            gender = st.selectbox(FRIENDLY_LABELS["gender"], options=cat_opts["gender"])
            senior_choice = st.selectbox(
                FRIENDLY_LABELS["SeniorCitizen"],
                options=["No (0)", "Yes (1)"],
                index=0,
            )
            senior_citizen = 1 if senior_choice.startswith("Yes") else 0
            partner = st.selectbox(FRIENDLY_LABELS["Partner"], options=cat_opts["Partner"])
            dependents = st.selectbox(FRIENDLY_LABELS["Dependents"], options=cat_opts["Dependents"])

        with c2:
            st.markdown(f"**Account & Billing**")
            contract = st.selectbox(FRIENDLY_LABELS["Contract"], options=cat_opts["Contract"])
            paperless = st.selectbox(FRIENDLY_LABELS["PaperlessBilling"], options=cat_opts["PaperlessBilling"])
            payment_method = st.selectbox(FRIENDLY_LABELS["PaymentMethod"], options=cat_opts["PaymentMethod"])
            tenure = st.number_input(
                FRIENDLY_LABELS["tenure"],
                min_value=0,
                max_value=120,
                value=int(num_ranges["tenure"]["median"]),
                step=1,
                help=f"Training dataset range: {int(num_ranges['tenure']['min'])} to {int(num_ranges['tenure']['max'])} months.",
            )

        with c3:
            st.markdown(f"**Charges**")
            monthly_charges = st.number_input(
                FRIENDLY_LABELS["MonthlyCharges"],
                min_value=0.0,
                max_value=500.0,
                value=float(num_ranges["MonthlyCharges"]["median"]),
                step=0.50,
                format="%.2f",
                help=f"Training dataset range: ${num_ranges['MonthlyCharges']['min']:.2f} to ${num_ranges['MonthlyCharges']['max']:.2f}.",
            )
            total_charges = st.number_input(
                FRIENDLY_LABELS["TotalCharges"],
                min_value=0.0,
                max_value=50000.0,
                value=float(num_ranges["TotalCharges"]["median"]),
                step=10.0,
                format="%.2f",
                help=f"Training dataset range: ${num_ranges['TotalCharges']['min']:.2f} to ${num_ranges['TotalCharges']['max']:,.2f}.",
            )
            auto_total_note = st.checkbox(
                "Auto-estimate Total Charges as Tenure × Monthly Charges",
                value=False,
                help="Optional helper for quick demos when you don't know the exact historical bill total.",
            )

        st.markdown("---")
        st.markdown("**Subscribed Services** *(dependent options adjust automatically from Section 1)*")
        sv1, sv2, sv3, sv4 = st.columns(4)
        with sv1:
            multiple_lines = st.selectbox(
                FRIENDLY_LABELS["MultipleLines"],
                options=multiple_lines_opts,
                disabled=(phone_service == "No"),
            )
            online_security = st.selectbox(
                FRIENDLY_LABELS["OnlineSecurity"],
                options=addon_opts["OnlineSecurity"],
                disabled=(internet_service == "No"),
            )
        with sv2:
            online_backup = st.selectbox(
                FRIENDLY_LABELS["OnlineBackup"],
                options=addon_opts["OnlineBackup"],
                disabled=(internet_service == "No"),
            )
            device_protection = st.selectbox(
                FRIENDLY_LABELS["DeviceProtection"],
                options=addon_opts["DeviceProtection"],
                disabled=(internet_service == "No"),
            )
        with sv3:
            tech_support = st.selectbox(
                FRIENDLY_LABELS["TechSupport"],
                options=addon_opts["TechSupport"],
                disabled=(internet_service == "No"),
            )
            streaming_tv = st.selectbox(
                FRIENDLY_LABELS["StreamingTV"],
                options=addon_opts["StreamingTV"],
                disabled=(internet_service == "No"),
            )
        with sv4:
            streaming_movies = st.selectbox(
                FRIENDLY_LABELS["StreamingMovies"],
                options=addon_opts["StreamingMovies"],
                disabled=(internet_service == "No"),
            )

        submitted = st.form_submit_button("Predict Churn Risk", type="primary", width="stretch")

    if submitted:
        effective_total = round(float(tenure) * float(monthly_charges), 2) if auto_total_note else float(total_charges)

        customer = {
            "gender": gender,
            "SeniorCitizen": int(senior_citizen),
            "Partner": partner,
            "Dependents": dependents,
            "tenure": int(tenure),
            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless,
            "PaymentMethod": payment_method,
            "MonthlyCharges": float(monthly_charges),
            "TotalCharges": effective_total,
        }

        is_valid, errors, warnings = validate_customer_input(customer, feature_columns, cat_opts)
        if not is_valid:
            for err in errors:
                st.error(err)
            return

        for warn in warnings:
            st.warning(warn)

        # Build DataFrame with the EXACT feature column order expected by the pipeline
        input_df = pd.DataFrame([customer], columns=feature_columns)

        try:
            pred_class = int(model.predict(input_df)[0])
            churn_prob = float(model.predict_proba(input_df)[0, 1])
        except Exception as exc:
            st.error(f"Could not generate prediction with the saved model pipeline: {exc}")
            return

        risk_label, risk_color, risk_note = classify_risk(churn_prob)
        pred_label = "Likely to Churn" if pred_class == 1 else "Likely to Stay"
        recommendations = generate_recommendations(customer, churn_prob, risk_label)

        result_record = {
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "prediction": pred_label,
            "predicted_class": pred_class,
            "churn_probability_pct": round(churn_prob * 100, 2),
            "risk_level": risk_label,
            "model_used": metrics["selected_model"],
            **customer,
            "retention_recommendations": " | ".join(f"{t}: {b}" for t, b in recommendations),
        }

        # Persist latest result and session log for CSV download
        st.session_state["latest_prediction"] = result_record
        history = st.session_state.setdefault("prediction_history", [])
        history.append(result_record)

        if auto_total_note:
            st.info(f"Used auto-estimated Total Charges: **${effective_total:,.2f}** (Tenure × Monthly Charges).")

    # Display the latest prediction if one has been run in this session
    latest = st.session_state.get("latest_prediction")
    if latest:
        churn_prob = latest["churn_probability_pct"] / 100.0
        risk_label, risk_color, risk_note = classify_risk(churn_prob)

        st.markdown("---")
        st.subheader("3. Prediction Result & Risk Classification")

        res_left, res_right = st.columns([1.15, 1.0])

        with res_left:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=latest["churn_probability_pct"],
                    number={"suffix": "%", "font": {"color": TEXT_PRIMARY, "size": 42}},
                    title={"text": "Estimated Churn Probability", "font": {"color": TEXT_PRIMARY, "size": 16}},
                    gauge={
                        "axis": {"range": [0, 100], "tickcolor": TEXT_MUTED, "tickfont": {"color": TEXT_MUTED}},
                        "bar": {"color": risk_color, "thickness": 0.28},
                        "bgcolor": CARD_BG,
                        "borderwidth": 1,
                        "bordercolor": BORDER_COLOR,
                        "steps": [
                            {"range": [0, 30], "color": "rgba(34,197,94,0.22)"},
                            {"range": [30, 60], "color": "rgba(245,158,11,0.22)"},
                            {"range": [60, 100], "color": "rgba(239,68,68,0.22)"},
                        ],
                        "threshold": {
                            "line": {"color": TEXT_PRIMARY, "width": 3},
                            "thickness": 0.8,
                            "value": 50,
                        },
                    },
                )
            )
            apply_dark_chart_style(fig_gauge, height=290)
            fig_gauge.update_layout(margin=dict(l=24, r=24, t=54, b=10))
            st.plotly_chart(fig_gauge, width="stretch", theme=None)

        with res_right:
            pred_color = COLOR_DANGER if latest["predicted_class"] == 1 else COLOR_SAFE
            st.markdown(
                f"""
                <div class="cg-card" style="border-top: 3px solid {risk_color}; margin-top: 0.7rem;">
                    <div class="cg-kpi-label">Model Prediction (0.50 cutoff)</div>
                    <div style="font-size:1.65rem; font-weight:700; color:{pred_color}; margin-bottom:0.65rem;">
                        {latest['prediction']}
                    </div>
                    <div class="cg-kpi-label">Risk Classification</div>
                    <span class="cg-badge" style="background-color:{risk_color}22; color:{risk_color}; border:1px solid {risk_color};">
                        {risk_label} ({latest['churn_probability_pct']:.2f}%)
                    </span>
                    <p style="color:{TEXT_MUTED}; font-size:0.9rem; margin-top:0.75rem; margin-bottom:0;">
                        {risk_note}
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            st.download_button(
                label="Download This Prediction (CSV)",
                data=records_to_csv_bytes([latest]),
                file_name=f"churnguard_prediction_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        st.subheader("4. General Retention Recommendations")
        customer_subset = {col: latest[col] for col in feature_columns}
        recs = generate_recommendations(customer_subset, churn_prob, risk_label)
        for topic, body in recs:
            st.markdown(
                f"""
                <div class="cg-rec-item" style="border-left-color: {risk_color};">
                    <div class="cg-rec-title">{topic}</div>
                    <p class="cg-rec-body">{body}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        st.caption(
            "Disclaimer: These recommendations are general retention ideas based on customer attributes and historical "
            "patterns in the dataset. They **do not guarantee** that a customer will remain subscribed."
        )

    history = st.session_state.get("prediction_history", [])
    if history:
        st.markdown("---")
        with st.expander(f"Prediction Session History ({len(history)} predictions)", expanded=(len(history) > 1)):
            hist_df = pd.DataFrame(history)[
                ["timestamp", "prediction", "churn_probability_pct", "risk_level", "Contract", "InternetService", "PaymentMethod", "tenure", "MonthlyCharges", "TotalCharges"]
            ]
            st.dataframe(hist_df, width="stretch", hide_index=True)
            h1, h2 = st.columns([2, 1])
            with h1:
                st.download_button(
                    label=f"Download All {len(history)} Session Predictions (CSV)",
                    data=records_to_csv_bytes(history),
                    file_name="churnguard_session_predictions.csv",
                    mime="text/csv",
                    width="stretch",
                )
            with h2:
                if st.button("Clear Session History", width="stretch"):
                    st.session_state["prediction_history"] = []
                    st.session_state.pop("latest_prediction", None)
                    st.rerun()


# ---------------------------------------------------------------------------
# Page 4: Model Performance
# ---------------------------------------------------------------------------
def render_model_performance(metrics: dict) -> None:
    st.markdown(
        """
        <div class="cg-hero">
            <h1>Model Performance</h1>
            <p>Verified test-set evaluation metrics loaded directly from <code>models/model_metrics.json</code> and saved Step 3 charts.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    winner = metrics["selected_model"]
    wm = metrics["models"][winner]
    split = metrics["split"]

    st.markdown(
        f"""
        <div class="cg-card" style="border-left: 4px solid {ACCENT_CYAN};">
            <div style="font-size:1.1rem; font-weight:700; color:{TEXT_PRIMARY};">
                Selected Production Model: {winner}
            </div>
            <div style="color:{TEXT_MUTED}; font-size:0.9rem; margin-top:0.25rem;">
                {metrics.get('selection_reason', '')}
            </div>
            <div style="color:{TEXT_MUTED}; font-size:0.83rem; margin-top:0.35rem;">
                Evaluation setup: {split['strategy']} &nbsp;|&nbsp; Train: {split['train_rows']:,} rows &nbsp;|&nbsp;
                Test: {split['test_rows']:,} rows &nbsp;|&nbsp; Churn rate: {split['test_churn_rate'] * 100:.2f}% &nbsp;|&nbsp;
                random_state={split['random_state']}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    m1, m2, m3, m4, m5 = st.columns(5)
    with m1:
        render_kpi_card("Accuracy", f"{wm['accuracy']:.4f}", f"{wm['accuracy'] * 100:.2f}% overall", ACCENT_CYAN)
    with m2:
        render_kpi_card("Precision", f"{wm['precision']:.4f}", f"{wm['precision'] * 100:.2f}% churn precision", ACCENT_CYAN)
    with m3:
        render_kpi_card("Recall", f"{wm['recall']:.4f}", f"{wm['recall'] * 100:.2f}% churners caught", COLOR_WARN)
    with m4:
        render_kpi_card("F1-score", f"{wm['f1_score']:.4f}", "Balance of Precision & Recall", COLOR_SAFE)
    with m5:
        render_kpi_card("ROC-AUC", f"{wm['roc_auc']:.4f}", "Ranking quality", COLOR_SAFE)

    st.subheader("Side-by-Side Model Comparison (Same Test Set)")
    rows = []
    for name, m in metrics["models"].items():
        cm = m["confusion_matrix"]
        rows.append(
            {
                "Model": name,
                "Selected": "Yes" if name == winner else "No",
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "TN": cm["tn"],
                "FP": cm["fp"],
                "FN": cm["fn"],
                "TP": cm["tp"],
            }
        )
    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    st.subheader("Confusion Matrix Comparison")
    cm_fig = load_plotly_figure_from_html(CM_CHART_PATH)
    if cm_fig is not None:
        cm_fig.update_layout(height=450, margin=dict(l=20, r=20, t=70, b=30))
        st.plotly_chart(cm_fig, width="stretch", theme=None)
    elif CM_CHART_PATH.exists():
        components.html(CM_CHART_PATH.read_text(encoding="utf-8", errors="ignore"), height=480, scrolling=True)
    else:
        st.warning("Saved chart `assets/confusion_matrix_comparison.html` was not found.")

    st.subheader("ROC Curve Comparison")
    roc_fig = load_plotly_figure_from_html(ROC_CHART_PATH)
    if roc_fig is not None:
        roc_fig.update_layout(height=470, margin=dict(l=20, r=20, t=60, b=30), legend=dict(x=0.52, y=0.10))
        st.plotly_chart(roc_fig, width="stretch", theme=None)
    elif ROC_CHART_PATH.exists():
        components.html(ROC_CHART_PATH.read_text(encoding="utf-8", errors="ignore"), height=520, scrolling=True)
    else:
        st.warning("Saved chart `assets/roc_curve_comparison.html` was not found.")

    st.markdown(
        f"""
        <div class="cg-card">
            <h4 style="margin-top:0; color:{TEXT_PRIMARY};">Honest Limitations &amp; Interpretation</h4>
            <ul style="color:{TEXT_MUTED}; line-height:1.65; padding-left:1.2rem; margin-bottom:0;">
                <li><strong style="color:{TEXT_PRIMARY};">Not perfect:</strong> On the {split['test_rows']:,}-customer test set, {winner} correctly identified <strong style="color:{TEXT_PRIMARY};">{wm['confusion_matrix']['tp']}</strong> churners, missed <strong style="color:{TEXT_PRIMARY};">{wm['confusion_matrix']['fn']}</strong> churners (FN), and raised <strong style="color:{TEXT_PRIMARY};">{wm['confusion_matrix']['fp']}</strong> false alarms (FP).</li>
                <li><strong style="color:{TEXT_PRIMARY};">Imbalanced dataset:</strong> About 73.5% of customers stayed and 26.5% churned, so Recall, F1-score, and ROC-AUC matter alongside Accuracy.</li>
                <li><strong style="color:{TEXT_PRIMARY};">Historical snapshot:</strong> Patterns come from the IBM Telco dataset and may differ for other industries or future time periods.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Main application entry point
# ---------------------------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="CHURNGUARD AI",
        page_icon="🛡️",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_custom_css()

    # Load all required artifacts safely with friendly error messages
    try:
        df = load_dataset()
        metrics = load_metrics()
        model = load_model()
    except Exception as exc:
        st.error(f"Startup Error: {exc}")
        st.info(
            "Make sure you run this app from `d:\\Desktop\\CHURNGUARD_AI` using:\n\n"
            "`.\\.venv\\Scripts\\python.exe -m streamlit run app.py`"
        )
        st.stop()

    # Sidebar branding & navigation
    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 0.4rem 0 0.8rem 0;">
                <div style="font-size: 1.35rem; font-weight: 800; color: {TEXT_PRIMARY}; letter-spacing: 0.04em;">
                    CHURNGUARD <span style="color: {ACCENT_CYAN};">AI</span>
                </div>
                <div style="font-size: 0.82rem; color: {TEXT_MUTED}; margin-top: 0.2rem;">
                    Customer Churn Prediction &amp;<br>Retention Intelligence System
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.markdown("---")
        page = st.radio(
            "Navigation",
            options=[
                "Executive Overview",
                "Churn Analytics",
                "Customer Prediction",
                "Model Performance",
            ],
            label_visibility="collapsed",
        )
        st.markdown("---")
        st.markdown(
            f"""
            <div class="cg-muted">
                <div><strong style="color:{TEXT_PRIMARY};">Dataset:</strong> {len(df):,} customers</div>
                <div><strong style="color:{TEXT_PRIMARY};">Model:</strong> {metrics['selected_model']}</div>
                <div><strong style="color:{TEXT_PRIMARY};">ROC-AUC:</strong> {metrics['models'][metrics['selected_model']]['roc_auc']:.4f}</div>
                <div style="margin-top:0.5rem;">Saved pipeline loaded via <code>joblib</code> (read-only inference).</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    if page == "Executive Overview":
        render_executive_overview(df, metrics)
    elif page == "Churn Analytics":
        render_churn_analytics(df)
    elif page == "Customer Prediction":
        render_prediction_page(model, metrics)
    elif page == "Model Performance":
        render_model_performance(metrics)


if __name__ == "__main__":
    main()
