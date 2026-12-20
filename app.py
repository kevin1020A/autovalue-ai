import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# Page Config & Premium Styling
# ==============================================================================
st.set_page_config(
    page_title="AutoVal AI · Used Car Price & XAI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #132238 0%, #0b111b 55%, #070b12 100%);
            color: #e6edf7;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0f1928 0%, #0a111c 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        .hero-card {
            background: linear-gradient(135deg, rgba(30, 58, 95, 0.45), rgba(15, 23, 42, 0.78));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 18px;
            padding: 22px 26px;
            margin-bottom: 18px;
            box-shadow: 0 14px 34px rgba(0, 0, 0, 0.28);
        }
        .hero-badge {
            display: inline-block;
            font-size: 12px;
            font-weight: 600;
            letter-spacing: 0.4px;
            color: #7dd3fc;
            background: rgba(56, 189, 248, 0.14);
            border: 1px solid rgba(56, 189, 248, 0.35);
            padding: 4px 10px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .hero-title {
            font-size: 28px;
            font-weight: 700;
            margin: 0 0 6px 0;
            color: #f8fafc;
        }
        .hero-sub {
            font-size: 14px;
            color: #9fb0c7;
            margin: 0;
        }
        .kpi-card {
            background: rgba(15, 23, 42, 0.72);
            border: 1px solid rgba(148, 163, 184, 0.18);
            border-radius: 16px;
            padding: 18px 20px;
            box-shadow: 0 8px 24px rgba(0, 0, 0, 0.2);
        }
        .kpi-label {
            font-size: 12px;
            text-transform: uppercase;
            letter-spacing: 0.6px;
            color: #94a3b8;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 28px;
            font-weight: 700;
            color: #f8fafc;
            margin: 0;
        }
        .kpi-note {
            font-size: 12px;
            color: #64748b;
            margin-top: 4px;
        }
        .req-pill {
            display: inline-block;
            font-size: 11px;
            font-weight: 600;
            color: #fca5a5;
            background: rgba(239, 68, 68, 0.14);
            border: 1px solid rgba(239, 68, 68, 0.32);
            padding: 1px 7px;
            border-radius: 999px;
            margin-left: 6px;
        }
        .section-card {
            background: rgba(15, 23, 42, 0.62);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 16px;
            padding: 18px 20px;
            margin-top: 10px;
        }
        div[data-testid="stDataFrame"] {
            border-radius: 12px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.16);
        }
    </style>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Constants & Defaults
# ==============================================================================
REFERENCE_YEAR = 2022
ENGINEERED_FEATURES = {"car_age", "mileage_per_year"}
REQUIRED_FEATURES = ["year", "mileage", "make_name"]

DEFAULT_VALUES = {
    "year": 2019,
    "mileage": 45000.0,
    "make_name": "Toyota",
    "model_name": "Camry",
    "body_type": "Sedan",
    "fuel_type": "Gasoline",
    "transmission": "Automatic",
    "wheel_system": "FWD",
    "horsepower": 203.0,
    "engine_displacement": 2.5,
    "city_fuel_economy": 28.0,
    "highway_fuel_economy": 39.0,
    "franchise_dealer": 1.0,
}

NUMERIC_HINTS = {
    "year",
    "mileage",
    "car_age",
    "mileage_per_year",
    "horsepower",
    "engine_displacement",
    "city_fuel_economy",
    "highway_fuel_economy",
    "combine_mpg",
    "franchise_dealer",
    "owner_count",
    "seller_rating",
}


# ==============================================================================
# Bundle Loading & Schema Inspection
# ==============================================================================
@st.cache_resource
def load_bundle(path: str = "used_car_price_model.joblib"):
    raw = joblib.load(path)
    if isinstance(raw, dict):
        return raw
    return {"model": raw}


def extract_column_transformer_types(model, bundle: dict):
    num_cols = set()
    cat_cols = set()

    candidates = [model, bundle.get("preprocessor")]
    for obj in candidates:
        if obj is None:
            continue
        ct = None
        if hasattr(obj, "transformers_"):
            ct = obj
        elif hasattr(obj, "named_steps"):
            for step in obj.named_steps.values():
                if hasattr(step, "transformers_"):
                    ct = step
                    break
        if ct is None:
            continue

        for name, transformer, cols in ct.transformers_:
            if name == "remainder" and transformer == "drop":
                continue
            if cols is None or isinstance(cols, slice):
                continue
            col_list = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else [cols]
            t_str = str(transformer).lower()
            is_num = any(k in t_str for k in ["num", "scaler", "imputer", "numeric"]) and "onehot" not in t_str and "cat" not in t_str
            if hasattr(transformer, "named_steps"):
                step_names = " ".join(transformer.named_steps.keys()).lower()
                if "onehot" in step_names or "encoder" in step_names:
                    is_num = False
                elif "scaler" in step_names or "imputer" in step_names:
                    is_num = True
            for c in col_list:
                if is_num:
                    num_cols.add(c)
                else:
                    cat_cols.add(c)

    return num_cols, cat_cols


def is_numeric_feature(col: str, background_X: pd.DataFrame | None, ct_num_cols: set, ct_cat_cols: set) -> bool:
    if col in ct_num_cols and col not in ct_cat_cols:
        return True
    if col in ct_cat_cols and col not in ct_num_cols:
        return False
    if col in NUMERIC_HINTS:
        return True
    if isinstance(background_X, pd.DataFrame) and col in background_X.columns:
        series = background_X[col]
        if pd.api.types.is_numeric_dtype(series):
            return True
        converted = pd.to_numeric(series, errors="coerce")
        if converted.notna().mean() > 0.8:
            return True
    val = DEFAULT_VALUES.get(col)
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def get_default_for_feature(col: str, background_X: pd.DataFrame | None, numeric: bool):
    if col in DEFAULT_VALUES:
        val = DEFAULT_VALUES[col]
        if numeric and isinstance(val, str):
            return 0.0
        return val
    if isinstance(background_X, pd.DataFrame) and col in background_X.columns:
        ref = background_X[col]
        if numeric:
            converted = pd.to_numeric(ref, errors="coerce")
            med = converted.median()
            return float(med) if pd.notna(med) else 0.0
        mode = ref.dropna().astype(str)
        mode = mode[~mode.isin(["", "nan", "None", "N/A", "Unknown"])]
        vc = mode.value_counts()
        return str(vc.index[0]) if len(vc) > 0 else "Unknown"
    if col == "mileage":
        return 45000.0
    if col == "year":
        return 2019
    return 0.0 if numeric else "Unknown"


def build_input_df(
    values: dict,
    features: list[str] | None,
    background_X: pd.DataFrame | None,
    ct_num_cols: set,
    ct_cat_cols: set,
) -> pd.DataFrame:
    row = dict(values)
    year = float(row.get("year", REFERENCE_YEAR))
    mileage = float(row.get("mileage", 0.0))
    car_age = max(0.0, REFERENCE_YEAR - year)
    row["car_age"] = car_age
    row["mileage_per_year"] = mileage / max(1.0, car_age)

    df = pd.DataFrame([row])
    if features:
        for col in features:
            if col not in df.columns:
                df[col] = np.nan
        df = df[features]

        for col in features:
            numeric = is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols)
            if numeric:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                if df[col].isna().all():
                    default_num = get_default_for_feature(col, background_X, True)
                    df[col] = float(default_num) if pd.notna(default_num) else np.nan
            else:
                df[col] = df[col].astype(str)
                df.loc[df[col].isin(["", "nan", "None", "N/A"]), col] = np.nan
    return df


def compute_waterfall_contributions(bundle: dict, input_df: pd.DataFrame, prediction: float):
    model = bundle.get("model")
    preprocessor = bundle.get("preprocessor")
    background_X = bundle.get("background_X")
    base_value = float(bundle.get("baseline_price", prediction))

    try:
        import shap

        if preprocessor is not None and isinstance(background_X, pd.DataFrame):
            X_bg_t = preprocessor.transform(background_X)
            X_in_t = preprocessor.transform(input_df)
            feature_names = (
                list(preprocessor.get_feature_names_out())
                if hasattr(preprocessor, "get_feature_names_out")
                else [f"f_{i}" for i in range(X_in_t.shape[1])]
            )
            explainer = shap.Explainer(model, X_bg_t, feature_names=feature_names)
            shap_vals = explainer(X_in_t)
            vals = np.asarray(shap_vals.values)[0]
            base_val = float(np.asarray(shap_vals.base_values).reshape(-1)[0])

            grouped = {}
            for name, v in zip(feature_names, vals):
                root = name.split("__")[-1].split("_")[0] if "__" in name else name
                grouped[root] = grouped.get(root, 0.0) + float(v)
            return base_val, grouped, "SHAP Explainer"
    except Exception:
        pass

    contributions = {}
    for col in input_df.columns:
        perturbed = input_df.copy()
        is_num = pd.api.types.is_numeric_dtype(perturbed[col])
        fallback_val = get_default_for_feature(col, background_X, is_num)
        perturbed[col] = float(fallback_val) if is_num else str(fallback_val)
        try:
            alt_pred = float(model.predict(perturbed)[0])
            contributions[col] = prediction - alt_pred
        except Exception:
            contributions[col] = 0.0

    return base_value, contributions, "Feature Impact Fallback (Leave-One-Out)"


def plot_waterfall(base_value: float, contributions: dict, prediction: float, top_n: int = 8):
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_items = items[:top_n]
    other_sum = sum(v for _, v in items[top_n:])
    if abs(other_sum) > 1e-6:
        top_items.append(("Other features", other_sum))

    labels = ["Base Price"] + [k for k, _ in top_items] + ["Predicted"]

    running = base_value
    bottoms = [0.0]
    heights = [base_value]
    colors = ["#64748b"]

    for _, delta in top_items:
        if delta >= 0:
            bottoms.append(running)
            heights.append(delta)
            colors.append("#22c55e")
        else:
            bottoms.append(running + delta)
            heights.append(abs(delta))
            colors.append("#ef4444")
        running += delta

    bottoms.append(0.0)
    heights.append(prediction)
    colors.append("#38bdf8")

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10.5, 4.9))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.58, edgecolor="#1e293b", linewidth=0.8)

    connector_y = base_value
    for i, (_, delta) in enumerate(top_items):
        ax.plot([i + 0.29, i + 1 - 0.29], [connector_y, connector_y], linestyle="--", color="#64748b", linewidth=1)
        connector_y += delta
    ax.plot([len(top_items) + 0.29, len(labels) - 1 - 0.29], [connector_y, connector_y], linestyle="--", color="#64748b", linewidth=1)

    for i, bar in enumerate(bars):
        top_y = bottoms[i] + heights[i]
        if i == 0:
            txt = f"${base_value:,.0f}"
        elif i == len(bars) - 1:
            txt = f"${prediction:,.0f}"
        else:
            delta = top_items[i - 1][1]
            txt = f"{'+' if delta >= 0 else '-'}${abs(delta):,.0f}"
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            top_y + max(prediction, base_value) * 0.015,
            txt,
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color="#e2e8f0",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=24, ha="right", fontsize=9.5, color="#cbd5e1")
    ax.set_ylabel("Price ($)", color="#cbd5e1")
    ax.set_title("Waterfall Price Attribution", fontsize=12, fontweight="bold", color="#f8fafc", pad=12)
    ax.grid(axis="y", linestyle=":", color="#334155", alpha=0.65)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    plt.tight_layout()
    return fig


# ==============================================================================
# Header
# ==============================================================================
st.markdown(
    """
    <div class="hero-card">
        <div class="hero-badge">EXPLAINABLE AI · USED CAR VALUATION</div>
        <h1 class="hero-title">🚗 Used Car Price Predictor</h1>
        <p class="hero-sub">Estimate used car prices with an interactive Waterfall chart showing how each feature shifts the prediction.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Load Model Bundle
# ==============================================================================
try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Failed to load used_car_price_model.joblib: {exc}")
    st.stop()

model = bundle.get("model")
features = bundle.get("features")
background_X = bundle.get("background_X")

if model is None:
    st.error("Model object was not found inside used_car_price_model.joblib.")
    st.stop()

ct_num_cols, ct_cat_cols = extract_column_transformer_types(model, bundle)

active_features = list(features) if features else list(DEFAULT_VALUES.keys())
required_present = [f for f in REQUIRED_FEATURES if f in active_features or f in DEFAULT_VALUES]
optional_present = [f for f in active_features if f not in REQUIRED_FEATURES and f not in ENGINEERED_FEATURES]

for col in required_present + optional_present:
    key = f"field_{col}"
    numeric = is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols)
    default_val = get_default_for_feature(col, background_X, numeric)
    if key not in st.session_state:
        if col == "year":
            st.session_state[key] = int(default_val)
        elif numeric:
            st.session_state[key] = float(default_val)
        else:
            st.session_state[key] = str(default_val)
    else:
        cur = st.session_state[key]
        if numeric and isinstance(cur, str):
            parsed = pd.to_numeric(cur, errors="coerce")
            st.session_state[key] = int(parsed) if col == "year" and pd.notna(parsed) else (float(parsed) if pd.notna(parsed) else float(default_val))
        elif not numeric and isinstance(cur, (int, float)):
            st.session_state[key] = str(cur)

# ==============================================================================
# Sidebar Controls (Defaults + Required vs Optional)
# ==============================================================================
with st.sidebar:
    st.markdown("### 📌 Required Features")
    st.caption("All fields are pre-populated with default values and can be adjusted.")
    user_values = {}

    for col in required_present:
        key = f"field_{col}"
        st.markdown(f"**{col}** <span class='req-pill'>Required</span>", unsafe_allow_html=True)
        if col == "year":
            user_values[col] = st.number_input(
                "year_input",
                min_value=1950,
                max_value=2026,
                step=1,
                key=key,
                label_visibility="collapsed",
            )
        elif col == "mileage":
            user_values[col] = st.number_input(
                "mileage_input",
                min_value=0.0,
                max_value=1000000.0,
                step=1000.0,
                key=key,
                label_visibility="collapsed",
            )
        else:
            user_values[col] = st.text_input(
                f"{col}_input",
                key=key,
                label_visibility="collapsed",
            )

    st.markdown("---")
    with st.expander("⚙️ Optional Features (Defaulted)", expanded=True):
        for col in optional_present:
            key = f"field_{col}"
            if is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols):
                user_values[col] = st.number_input(col, key=key)
            else:
                user_values[col] = st.text_input(col, key=key)

    if st.button("↺ Reset to Defaults", use_container_width=True):
        for col in required_present + optional_present:
            key = f"field_{col}"
            numeric = is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols)
            default_val = get_default_for_feature(col, background_X, numeric)
            if col == "year":
                st.session_state[key] = int(default_val)
            elif numeric:
                st.session_state[key] = float(default_val)
            else:
                st.session_state[key] = str(default_val)
        st.rerun()

# ==============================================================================
# Validation & Prediction
# ==============================================================================
missing_required = [col for col in required_present if str(user_values.get(col, "")).strip() == ""]
if missing_required:
    st.error(f"Please fill in the required fields: {', '.join(missing_required)}")
    st.stop()

input_df = build_input_df(user_values, features, background_X, ct_num_cols, ct_cat_cols)

try:
    prediction = float(model.predict(input_df)[0])
except Exception as exc:
    st.error(f"Prediction failed: {exc}")
    with st.expander("Debug input dtypes & values"):
        st.write(input_df.dtypes.astype(str))
        st.dataframe(input_df, use_container_width=True)
    st.stop()

car_age = int(input_df["car_age"].iloc[0]) if "car_age" in input_df.columns else max(0, REFERENCE_YEAR - int(user_values.get("year", REFERENCE_YEAR)))
mileage_per_year = float(input_df["mileage_per_year"].iloc[0]) if "mileage_per_year" in input_df.columns else float(user_values.get("mileage", 0.0)) / max(1.0, car_age)

# ==============================================================================
# KPI Cards
# ==============================================================================
c1, c2, c3 = st.columns(3)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Predicted Price</div>
            <p class="kpi-value">${prediction:,.0f}</p>
            <div class="kpi-note">Current model estimate</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Car Age (Ref. 2022)</div>
            <p class="kpi-value">{car_age} yrs</p>
            <div class="kpi-note">Derived from model year</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card">
            <div class="kpi-label">Mileage / Year</div>
            <p class="kpi-value">{mileage_per_year:,.0f}</p>
            <div class="kpi-note">Average annual mileage</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

# ==============================================================================
# Explainable AI — Waterfall & Attribution Table
# ==============================================================================
st.markdown(
    """
    <div class="section-card">
        <h3 style="margin:0 0 4px 0; color:#f8fafc;">📊 Explainable AI — Price Breakdown</h3>
    </div>
    """,
    unsafe_allow_html=True,
)

base_value, contributions, method_used = compute_waterfall_contributions(bundle, input_df, prediction)
st.caption(f"Method: {method_used} · Green increases price · Red decreases price · Blue is final prediction")

fig = plot_waterfall(base_value, contributions, prediction)
st.pyplot(fig, use_container_width=True)

contrib_df = (
    pd.DataFrame(
        [
            {
                "Feature": k,
                "Impact ($)": round(float(v), 2),
                "Effect": "↑ Increases Price" if v >= 0 else "↓ Decreases Price",
            }
            for k, v in contributions.items()
        ]
    )
    .sort_values(by="Impact ($)", key=lambda s: s.abs(), ascending=False)
    .reset_index(drop=True)
)
st.dataframe(contrib_df, use_container_width=True, hide_index=True)
