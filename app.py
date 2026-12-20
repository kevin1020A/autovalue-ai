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

HERO_CAR_IMAGE = "https://images.unsplash.com/photo-1544636331-e26879cd4d9b?auto=format&fit=crop&w=1600&q=85"

st.markdown(
    """
    <style>
        .stApp {
            background: radial-gradient(circle at top right, #132238 0%, #0b111b 55%, #070b12 100%);
            color: #e6edf7;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, #0d1624 0%, #090f1a 100%);
            border-right: 1px solid rgba(148, 163, 184, 0.16);
        }
        .brand-box {
            padding: 10px 6px 16px 6px;
            border-bottom: 1px solid rgba(148, 163, 184, 0.14);
            margin-bottom: 14px;
        }
        .brand-title {
            font-size: 22px;
            font-weight: 800;
            color: #f8fafc;
            margin: 0;
        }
        .brand-sub {
            font-size: 12px;
            color: #7dd3fc;
            margin: 2px 0 0 0;
            letter-spacing: 0.4px;
        }
        .hero-wrapper {
            position: relative;
            border-radius: 22px;
            overflow: hidden;
            border: 1px solid rgba(148, 163, 184, 0.22);
            box-shadow: 0 20px 44px rgba(0, 0, 0, 0.38);
            margin-bottom: 22px;
            background: #0f172a;
        }
        .hero-img {
            width: 100%;
            height: 290px;
            object-fit: cover;
            object-position: center 55%;
            display: block;
            filter: brightness(0.76) contrast(1.08);
        }
        .hero-overlay {
            position: absolute;
            inset: 0;
            background: linear-gradient(90deg, rgba(7, 11, 18, 0.88) 0%, rgba(7, 11, 18, 0.40) 55%, rgba(7, 11, 18, 0.10) 100%);
            display: flex;
            flex-direction: column;
            justify-content: flex-end;
            padding: 28px 34px;
        }
        .hero-badge {
            display: inline-block;
            width: fit-content;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 0.8px;
            color: #7dd3fc;
            background: rgba(56, 189, 248, 0.16);
            border: 1px solid rgba(56, 189, 248, 0.42);
            padding: 4px 12px;
            border-radius: 999px;
            margin-bottom: 10px;
        }
        .hero-title {
            font-size: 36px;
            font-weight: 800;
            margin: 0 0 6px 0;
            color: #f8fafc;
        }
        .hero-sub {
            font-size: 14px;
            color: #cbd5e1;
            margin: 0;
            max-width: 560px;
        }
        .kpi-card {
            background: linear-gradient(145deg, rgba(20, 32, 52, 0.88), rgba(11, 18, 30, 0.94));
            border: 1px solid rgba(148, 163, 184, 0.22);
            border-radius: 16px;
            padding: 18px 22px;
            box-shadow: 0 10px 26px rgba(0, 0, 0, 0.24);
        }
        .kpi-label {
            font-size: 11px;
            font-weight: 600;
            text-transform: uppercase;
            letter-spacing: 0.7px;
            color: #94a3b8;
            margin-bottom: 6px;
        }
        .kpi-value {
            font-size: 30px;
            font-weight: 800;
            color: #f8fafc;
            margin: 0;
        }
        .kpi-value-accent {
            color: #38bdf8;
        }
        .kpi-note {
            font-size: 12px;
            color: #64748b;
            margin-top: 4px;
        }
        .section-header {
            background: rgba(15, 23, 42, 0.68);
            border: 1px solid rgba(148, 163, 184, 0.16);
            border-radius: 14px;
            padding: 14px 18px;
            margin: 8px 0 14px 0;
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
# Constants & Realistic Defaults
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
    "combine_mpg": 32.0,
    "fuel_tank_volume": 15.8,
    "width": 72.4,
    "height": 56.9,
    "length": 192.1,
    "wheelbase": 111.2,
    "back_legroom": 38.0,
    "front_legroom": 42.1,
    "maximum_seating": 5.0,
    "franchise_dealer": 1.0,
    "is_new": 0.0,
    "owner_count": 1.0,
    "seller_rating": 4.4,
    "daysonmarket": 35.0,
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
    "fuel_tank_volume",
    "width",
    "height",
    "length",
    "wheelbase",
    "back_legroom",
    "front_legroom",
    "maximum_seating",
    "franchise_dealer",
    "is_new",
    "owner_count",
    "seller_rating",
    "daysonmarket",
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

    for obj in [model, bundle.get("preprocessor")]:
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


def extract_known_categories(model, bundle: dict, background_X: pd.DataFrame | None, col: str) -> list[str]:
    options = []
    for obj in [model, bundle.get("preprocessor")]:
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

        for _, transformer, cols in ct.transformers_:
            col_list = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else []
            if col not in col_list:
                continue
            idx = col_list.index(col)
            ohe = transformer
            if hasattr(transformer, "named_steps"):
                for step in transformer.named_steps.values():
                    if hasattr(step, "categories_"):
                        ohe = step
                        break
            if hasattr(ohe, "categories_") and idx < len(ohe.categories_):
                options = sorted({str(v) for v in ohe.categories_[idx] if pd.notna(v) and str(v).strip() != ""})
                break
        if options:
            break

    if not options and isinstance(background_X, pd.DataFrame) and col in background_X.columns:
        vals = background_X[col].dropna().astype(str).unique().tolist()
        options = sorted([v for v in vals if v not in ("", "nan", "None", "N/A", "Unknown")])

    return options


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
            return 1.0
        return val
    if isinstance(background_X, pd.DataFrame) and col in background_X.columns:
        ref = background_X[col]
        if numeric:
            converted = pd.to_numeric(ref, errors="coerce")
            med = converted.median()
            return float(med) if pd.notna(med) else 1.0
        mode = ref.dropna().astype(str)
        mode = mode[~mode.isin(["", "nan", "None", "N/A", "Unknown"])]
        vc = mode.value_counts()
        return str(vc.index[0]) if len(vc) > 0 else "Toyota"
    if col == "mileage":
        return 45000.0
    if col == "year":
        return 2019
    return 1.0 if numeric else "Unknown"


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
    ref_row = input_df.copy()
    for col in input_df.columns:
        if col in ENGINEERED_FEATURES:
            continue
        is_num = pd.api.types.is_numeric_dtype(ref_row[col])
        baseline_val = get_default_for_feature(col, background_X, is_num)
        perturbed = ref_row.copy()
        perturbed[col] = float(baseline_val) if is_num else str(baseline_val)
        try:
            alt_pred = float(model.predict(perturbed)[0])
            contributions[col] = prediction - alt_pred
        except Exception:
            contributions[col] = 0.0

    for col in ENGINEERED_FEATURES:
        if col in input_df.columns:
            perturbed = ref_row.copy()
            perturbed[col] = 0.0
            try:
                alt_pred = float(model.predict(perturbed)[0])
                contributions[col] = prediction - alt_pred
            except Exception:
                contributions[col] = 0.0

    return base_value, contributions, "Default Baseline Attribution (Leave-One-Out)"


def plot_waterfall(base_value: float, contributions: dict, prediction: float, top_n: int = 8):
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_items = [it for it in items[:top_n] if abs(it[1]) > 1e-6]
    other_sum = sum(v for _, v in items[top_n:])
    if abs(other_sum) > 1e-6:
        top_items.append(("Other features", other_sum))

    labels = ["Base Price"] + [k.replace("_", " ").title() for k, _ in top_items] + ["Predicted"]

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
    fig, ax = plt.subplots(figsize=(11.2, 5.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.56, edgecolor="#1e293b", linewidth=0.9, zorder=3)

    connector_y = base_value
    for i, (_, delta) in enumerate(top_items):
        ax.plot([i + 0.28, i + 1 - 0.28], [connector_y, connector_y], linestyle="--", color="#475569", linewidth=1.1, zorder=2)
        connector_y += delta
    if top_items:
        ax.plot([len(top_items) + 0.28, len(labels) - 1 - 0.28], [connector_y, connector_y], linestyle="--", color="#475569", linewidth=1.1, zorder=2)

    y_max = max([b + h for b, h in zip(bottoms, heights)] + [prediction, base_value, 1.0])
    ax.set_ylim(0, y_max * 1.16)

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
            top_y + y_max * 0.02,
            txt,
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
            color="#f1f5f9",
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=22, ha="right", fontsize=9.5, color="#cbd5e1")
    ax.set_ylabel("Price ($)", color="#cbd5e1", fontsize=10)
    ax.set_title("Waterfall Price Attribution", fontsize=13, fontweight="bold", color="#f8fafc", pad=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="y", linestyle=":", color="#334155", alpha=0.6, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#334155")
    ax.spines["bottom"].set_color("#334155")
    plt.tight_layout()
    return fig


def plot_make_comparison(model, input_df: pd.DataFrame, make_options: list[str], selected_make: str):
    sample_makes = list(dict.fromkeys([selected_make] + make_options[:10]))[:10]
    rows = []
    for mk in sample_makes:
        temp = input_df.copy()
        temp["make_name"] = mk
        try:
            pred_val = float(model.predict(temp)[0])
        except Exception:
            continue
        rows.append((mk, pred_val))

    rows.sort(key=lambda t: t[1], reverse=True)
    labels = [r[0] for r in rows]
    vals = [r[1] for r in rows]
    colors = ["#38bdf8" if lbl == selected_make else "#475569" for lbl in labels]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.6)
    ax.set_title("Estimated Price by Make (Same Specs)", fontsize=11, fontweight="bold", color="#f8fafc", pad=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="x", linestyle=":", color="#334155", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f"  ${val:,.0f}", va="center", fontsize=8.5, color="#e2e8f0")
    plt.tight_layout()
    return fig


def plot_mileage_curve(model, input_df: pd.DataFrame):
    mileages = np.linspace(5000, 180000, 12)
    preds = []
    for m in mileages:
        temp = input_df.copy()
        if "mileage" in temp.columns:
            temp["mileage"] = m
        if "car_age" in temp.columns and "mileage_per_year" in temp.columns:
            age = max(1.0, float(temp["car_age"].iloc[0]))
            temp["mileage_per_year"] = m / age
        try:
            preds.append(float(model.predict(temp)[0]))
        except Exception:
            preds.append(np.nan)

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.patch.set_facecolor("#0f172a")
    ax.set_facecolor("#0f172a")
    ax.plot(mileages, preds, color="#38bdf8", linewidth=2.4, marker="o", markersize=5)
    ax.fill_between(mileages, preds, color="#38bdf8", alpha=0.14)
    ax.set_title("Price Sensitivity to Mileage", fontsize=11, fontweight="bold", color="#f8fafc", pad=10)
    ax.set_xlabel("Mileage", color="#cbd5e1")
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.grid(True, linestyle=":", color="#334155", alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()
    return fig


# ==============================================================================
# Load Model Bundle & Initialize Session State Defaults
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
make_options = extract_known_categories(model, bundle, background_X, "make_name")

for col in required_present + optional_present:
    key = f"field_{col}"
    numeric = is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols)
    default_val = get_default_for_feature(col, background_X, numeric)
    if col == "make_name" and make_options and str(default_val) not in make_options:
        default_val = make_options[0]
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


def get_current_values() -> dict:
    vals = {}
    for col in required_present + optional_present:
        vals[col] = st.session_state[f"field_{col}"]
    return vals


def run_and_store_prediction():
    user_values = get_current_values()
    input_df = build_input_df(user_values, features, background_X, ct_num_cols, ct_cat_cols)
    prediction = float(model.predict(input_df)[0])
    st.session_state["last_prediction"] = prediction
    st.session_state["last_input_df"] = input_df
    st.session_state["last_values"] = dict(user_values)


if "last_prediction" not in st.session_state:
    try:
        run_and_store_prediction()
    except Exception as exc:
        st.session_state["last_error"] = str(exc)

# ==============================================================================
# Clean Left Navigation Sidebar (Tabs Only)
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-box">
            <p class="brand-title">🚘 AutoVal AI</p>
            <p class="brand-sub">INTELLIGENT CAR VALUATION</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        ["Predict Price", "Explainable AI (Waterfall)", "Feature Relationships"],
        index=0,
    )
    st.markdown("---")
    if st.button("↺ Reset All Specs to Defaults", use_container_width=True):
        for col in required_present + optional_present:
            key = f"field_{col}"
            numeric = is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols)
            default_val = get_default_for_feature(col, background_X, numeric)
            if col == "make_name" and make_options and str(default_val) not in make_options:
                default_val = make_options[0]
            if col == "year":
                st.session_state[key] = int(default_val)
            elif numeric:
                st.session_state[key] = float(default_val)
            else:
                st.session_state[key] = str(default_val)
        try:
            run_and_store_prediction()
        except Exception:
            pass
        st.rerun()

# ==============================================================================
# Static Premium Hero Banner (Website Identity)
# ==============================================================================
st.markdown(
    f"""
    <div class="hero-wrapper">
        <img class="hero-img" src="{HERO_CAR_IMAGE}" alt="Luxury Supercar" />
        <div class="hero-overlay">
            <div class="hero-badge">MACHINE LEARNING · EXPLAINABLE VALUATION</div>
            <h1 class="hero-title">AutoVal AI</h1>
            <p class="hero-sub">Instant used car price estimation powered by scikit-learn, interactive Waterfall attribution, and market sensitivity analytics.</p>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ==============================================================================
# Page 1: Predict Price
# ==============================================================================
if page == "Predict Price":
    st.markdown("### Configure Vehicle Details")
    c_req1, c_req2, c_req3 = st.columns(3)
    with c_req1:
        st.number_input("Year (Required)", min_value=1950, max_value=2026, step=1, key="field_year")
    with c_req2:
        st.number_input("Mileage (Required)", min_value=0.0, max_value=1000000.0, step=1000.0, key="field_mileage")
    with c_req3:
        if make_options:
            if st.session_state["field_make_name"] not in make_options:
                st.session_state["field_make_name"] = make_options[0]
            st.selectbox("Make (Required)", options=make_options, key="field_make_name")
        else:
            st.text_input("Make (Required)", key="field_make_name")

    with st.expander("⚙️ Optional Specs (Pre-applied with realistic defaults)", expanded=True):
        cols = st.columns(3)
        for i, col in enumerate(optional_present):
            key = f"field_{col}"
            with cols[i % 3]:
                if is_numeric_feature(col, background_X, ct_num_cols, ct_cat_cols):
                    st.number_input(col.replace("_", " ").title(), key=key)
                else:
                    opts = extract_known_categories(model, bundle, background_X, col)
                    if opts and len(opts) <= 60:
                        if st.session_state[key] not in opts:
                            st.session_state[key] = opts[0]
                        st.selectbox(col.replace("_", " ").title(), options=opts, key=key)
                    else:
                        st.text_input(col.replace("_", " ").title(), key=key)

    if st.button("🚀 Predict Price", type="primary", use_container_width=True):
        try:
            run_and_store_prediction()
            st.session_state.pop("last_error", None)
        except Exception as exc:
            st.session_state["last_error"] = str(exc)

    if "last_error" in st.session_state and "last_prediction" not in st.session_state:
        st.error(f"Prediction failed: {st.session_state['last_error']}")
        st.stop()

    prediction = float(st.session_state["last_prediction"])
    input_df = st.session_state["last_input_df"]
    user_values = st.session_state.get("last_values", get_current_values())

    car_age = int(input_df["car_age"].iloc[0]) if "car_age" in input_df.columns else max(0, REFERENCE_YEAR - int(user_values.get("year", REFERENCE_YEAR)))
    mileage_per_year = float(input_df["mileage_per_year"].iloc[0]) if "mileage_per_year" in input_df.columns else float(user_values.get("mileage", 0.0)) / max(1.0, car_age)

    st.markdown("---")
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Predicted Price</div>
                <p class="kpi-value kpi-value-accent">${prediction:,.0f}</p>
                <div class="kpi-note">Last calculated prediction</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Car Age (Ref. {REFERENCE_YEAR})</div>
                <p class="kpi-value">{car_age} yrs</p>
                <div class="kpi-note">Calculated from model year</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f"""
            <div class="kpi-card">
                <div class="kpi-label">Mileage / Year</div>
                <p class="kpi-value">{mileage_per_year:,.0f}</p>
                <div class="kpi-note">Average annual usage</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

# ==============================================================================
# Page 2: Explainable AI (Waterfall)
# ==============================================================================
elif page == "Explainable AI (Waterfall)":
    input_df = st.session_state.get("last_input_df")
    prediction = st.session_state.get("last_prediction")
    if input_df is None or prediction is None:
        run_and_store_prediction()
        input_df = st.session_state["last_input_df"]
        prediction = st.session_state["last_prediction"]

    prediction = float(prediction)
    base_value, contributions, method_used = compute_waterfall_contributions(bundle, input_df, prediction)

    st.markdown(
        f"""
        <div class="section-header">
            <h3 style="margin:0 0 4px 0; color:#f8fafc;">📊 Waterfall Price Attribution</h3>
            <span style="font-size:13px; color:#94a3b8;">Method: {method_used} · Predicted Price: ${prediction:,.0f} · Green increases price · Red decreases price</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = plot_waterfall(base_value, contributions, prediction)
    st.pyplot(fig, use_container_width=True)

    contrib_rows = []
    for k, v in contributions.items():
        cur_val = input_df[k].iloc[0] if k in input_df.columns else "—"
        if isinstance(cur_val, float):
            cur_str = f"{cur_val:,.2f}" if not np.isnan(cur_val) else "—"
        else:
            cur_str = str(cur_val)
        contrib_rows.append(
            {
                "Feature": k.replace("_", " ").title(),
                "Current Value": cur_str,
                "Impact ($)": round(float(v), 2),
                "Effect": "↑ Increases Price" if v >= 0 else "↓ Decreases Price",
            }
        )

    contrib_df = (
        pd.DataFrame(contrib_rows)
        .sort_values(by="Impact ($)", key=lambda s: s.abs(), ascending=False)
        .reset_index(drop=True)
    )
    st.dataframe(contrib_df, use_container_width=True, hide_index=True)

# ==============================================================================
# Page 3: Feature Relationships
# ==============================================================================
else:
    input_df = st.session_state.get("last_input_df")
    user_values = st.session_state.get("last_values", get_current_values())
    if input_df is None:
        run_and_store_prediction()
        input_df = st.session_state["last_input_df"]
        user_values = st.session_state["last_values"]

    st.markdown(
        """
        <div class="section-header">
            <h3 style="margin:0 0 4px 0; color:#f8fafc;">📈 Feature Relationships & Sensitivity</h3>
            <span style="font-size:13px; color:#94a3b8;">Compare how changing the make or mileage shifts the predicted price using the last predicted specs.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if make_options:
            fig_make = plot_make_comparison(model, input_df, make_options, str(user_values.get("make_name", "")))
            st.pyplot(fig_make, use_container_width=True)
        else:
            st.info("No known make categories were found in the model bundle.")
    with col_b:
        fig_mile = plot_mileage_curve(model, input_df)
        st.pyplot(fig_mile, use_container_width=True)
