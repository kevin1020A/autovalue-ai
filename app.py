import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

# ==============================================================================
# Page Config
# ==============================================================================
st.set_page_config(
    page_title="AutoVal AI · Used Car Price & XAI",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

HERO_CAR_IMAGE = "https://images.unsplash.com/photo-1544636331-e26879cd4d9b?auto=format&fit=crop&w=1800&q=85"

if "dark_mode" not in st.session_state:
    st.session_state["dark_mode"] = True

# ==============================================================================
# Theme Palette Helper
# ==============================================================================
def apply_theme_css(dark_mode: bool):
    if dark_mode:
        app_bg = "radial-gradient(circle at top right, #132238 0%, #0b111b 55%, #070b12 100%)"
        text_main = "#e6edf7"
        sidebar_bg = "linear-gradient(180deg, #0d1624 0%, #090f1a 100%)"
        border_col = "rgba(148, 163, 184, 0.18)"
        brand_title = "#f8fafc"
        brand_sub = "#7dd3fc"
        card_bg = "linear-gradient(145deg, rgba(20, 32, 52, 0.88), rgba(11, 18, 30, 0.94))"
        section_bg = "rgba(15, 23, 42, 0.68)"
        kpi_val = "#f8fafc"
        kpi_label = "#94a3b8"
        kpi_note = "#64748b"
    else:
        app_bg = "linear-gradient(135deg, #f1f5f9 0%, #e2e8f0 50%, #f8fafc 100%)"
        text_main = "#0f172a"
        sidebar_bg = "linear-gradient(180deg, #ffffff 0%, #f1f5f9 100%)"
        border_col = "rgba(15, 23, 42, 0.14)"
        brand_title = "#0f172a"
        brand_sub = "#0284c7"
        card_bg = "linear-gradient(145deg, rgba(255, 255, 255, 0.96), rgba(241, 245, 249, 0.96))"
        section_bg = "rgba(255, 255, 255, 0.88)"
        kpi_val = "#0f172a"
        kpi_label = "#475569"
        kpi_note = "#64748b"

    st.markdown(
        f"""
        <style>
            .stApp {{
                background: {app_bg};
                color: {text_main};
            }}
            [data-testid="stSidebar"] {{
                background: {sidebar_bg};
                border-right: 1px solid {border_col};
            }}
            .brand-box {{
                padding: 10px 6px 16px 6px;
                border-bottom: 1px solid {border_col};
                margin-bottom: 14px;
            }}
            .brand-title {{
                font-size: 22px;
                font-weight: 800;
                color: {brand_title};
                margin: 0;
            }}
            .brand-sub {{
                font-size: 12px;
                color: {brand_sub};
                margin: 2px 0 0 0;
                letter-spacing: 0.4px;
            }}
            .hero-wrapper {{
                position: relative;
                width: 100%;
                height: 390px;
                border-radius: 22px;
                overflow: hidden;
                border: 1px solid {border_col};
                box-shadow: 0 22px 48px rgba(0, 0, 0, 0.30);
                margin-bottom: 26px;
                background: #0f172a;
            }}
            .hero-img {{
                position: absolute;
                inset: 0;
                width: 100%;
                height: 100%;
                object-fit: cover;
                object-position: center center;
                display: block;
                filter: brightness(0.80) contrast(1.06);
            }}
            .hero-overlay {{
                position: absolute;
                inset: 0;
                background: linear-gradient(90deg, rgba(7, 11, 18, 0.84) 0%, rgba(7, 11, 18, 0.36) 55%, rgba(7, 11, 18, 0.08) 100%);
                display: flex;
                flex-direction: column;
                justify-content: flex-end;
                padding: 34px 40px;
            }}
            .hero-badge {{
                display: inline-block;
                width: fit-content;
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.8px;
                color: #7dd3fc;
                background: rgba(56, 189, 248, 0.18);
                border: 1px solid rgba(56, 189, 248, 0.45);
                padding: 5px 13px;
                border-radius: 999px;
                margin-bottom: 12px;
            }}
            .hero-title {{
                font-size: 40px;
                font-weight: 800;
                margin: 0 0 8px 0;
                color: #f8fafc;
            }}
            .hero-sub {{
                font-size: 15px;
                color: #e2e8f0;
                margin: 0;
                max-width: 600px;
            }}
            .kpi-card {{
                background: {card_bg};
                border: 1px solid {border_col};
                border-radius: 16px;
                padding: 20px 24px;
                box-shadow: 0 10px 26px rgba(0, 0, 0, 0.14);
            }}
            .kpi-label {{
                font-size: 11px;
                font-weight: 700;
                text-transform: uppercase;
                letter-spacing: 0.7px;
                color: {kpi_label};
                margin-bottom: 6px;
            }}
            .kpi-value {{
                font-size: 32px;
                font-weight: 800;
                color: {kpi_val};
                margin: 0;
            }}
            .kpi-value-accent {{
                color: #0284c7;
            }}
            .kpi-note {{
                font-size: 12px;
                color: {kpi_note};
                margin-top: 4px;
            }}
            .section-header {{
                background: {section_bg};
                border: 1px solid {border_col};
                border-radius: 14px;
                padding: 16px 20px;
                margin: 8px 0 16px 0;
                color: {text_main};
            }}
            div[data-testid="stDataFrame"] {{
                border-radius: 12px;
                overflow: hidden;
                border: 1px solid {border_col};
            }}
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
            is_num = (
                any(k in t_str for k in ["num", "scaler", "imputer", "numeric"])
                and "onehot" not in t_str
                and "cat" not in t_str
            )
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
            est = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
            explainer = shap.Explainer(est, X_bg_t, feature_names=feature_names)
            shap_vals = explainer(X_in_t)
            vals = np.asarray(shap_vals.values)[0]
            base_val = float(np.asarray(shap_vals.base_values).reshape(-1)[0])

            grouped = {col: 0.0 for col in input_df.columns}
            for name, v in zip(feature_names, vals):
                clean = name.split("__")[-1]
                matched = next((col for col in input_df.columns if clean == col or clean.startswith(col + "_")), None)
                target = matched if matched else clean.split("_")[0]
                grouped[target] = grouped.get(target, 0.0) + float(v)
            return base_val, grouped, "SHAP Explainer"
    except Exception:
        pass

    try:
        import shap

        bg = background_X if isinstance(background_X, pd.DataFrame) and len(background_X) > 0 else input_df
        masker = shap.maskers.Independent(bg, max_samples=50)
        explainer = shap.PermutationExplainer(lambda X: model.predict(pd.DataFrame(X, columns=input_df.columns)), masker)
        sv = explainer(input_df)
        vals = np.asarray(sv.values)[0]
        base_val = float(np.asarray(sv.base_values).reshape(-1)[0])
        contributions = {col: float(v) for col, v in zip(input_df.columns, vals)}
        return base_val, contributions, "SHAP Permutation (Model-Agnostic)"
    except Exception:
        pass

    contributions = {}
    for col in input_df.columns:
        cur_val = input_df[col].iloc[0]
        perturbed = input_df.copy()
        if pd.api.types.is_numeric_dtype(perturbed[col]) and pd.notna(cur_val):
            delta_x = float(cur_val) * 0.10 if float(cur_val) != 0 else 1.0
            perturbed[col] = float(cur_val) + delta_x
            try:
                alt_pred = float(model.predict(perturbed)[0])
                contributions[col] = alt_pred - prediction
            except Exception:
                contributions[col] = 0.0
        else:
            contributions[col] = 0.0

    return base_value, contributions, "Local Sensitivity Fallback (+10% Perturbation)"


def plot_waterfall(base_value: float, contributions: dict, prediction: float, dark_mode: bool, top_n: int | None = None):
    items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)
    if top_n is not None and len(items) > top_n:
        top_items = items[:top_n]
        other_sum = sum(v for _, v in items[top_n:])
        if abs(other_sum) > 1e-6:
            top_items.append(("Other features", other_sum))
    else:
        top_items = items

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
    colors.append("#0ea5e9")

    bg_color = "#0f172a" if dark_mode else "#ffffff"
    fg_color = "#f1f5f9" if dark_mode else "#0f172a"
    sub_fg = "#cbd5e1" if dark_mode else "#334155"
    grid_col = "#334155" if dark_mode else "#cbd5e1"
    edge_col = "#1e293b" if dark_mode else "#e2e8f0"

    fig_w = max(11.5, min(22.0, 0.72 * len(labels) + 3.0))
    plt.style.use("dark_background" if dark_mode else "default")
    fig, ax = plt.subplots(figsize=(fig_w, 5.4))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)

    x = np.arange(len(labels))
    bars = ax.bar(x, heights, bottom=bottoms, color=colors, width=0.58, edgecolor=edge_col, linewidth=0.9, zorder=3)

    connector_y = base_value
    for i, (_, delta) in enumerate(top_items):
        ax.plot([i + 0.29, i + 1 - 0.29], [connector_y, connector_y], linestyle="--", color="#64748b", linewidth=1.0, zorder=2)
        connector_y += delta
    if top_items:
        ax.plot(
            [len(top_items) + 0.29, len(labels) - 1 - 0.29],
            [connector_y, connector_y],
            linestyle="--",
            color="#64748b",
            linewidth=1.0,
            zorder=2,
        )

    y_max = max([b + h for b, h in zip(bottoms, heights)] + [prediction, base_value, 1.0])
    ax.set_ylim(0, y_max * 1.18)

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
            fontsize=8.2,
            fontweight="bold",
            color=fg_color,
        )

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=32, ha="right", fontsize=8.8, color=sub_fg)
    ax.set_ylabel("Price ($)", color=sub_fg, fontsize=10)
    ax.set_title("Waterfall Price Attribution (All Features)", fontsize=13, fontweight="bold", color=fg_color, pad=14)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="y", linestyle=":", color=grid_col, alpha=0.65, zorder=1)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color(grid_col)
    ax.spines["bottom"].set_color(grid_col)
    plt.tight_layout()
    return fig


def plot_make_comparison(model, input_df: pd.DataFrame, make_options: list[str], selected_make: str, dark_mode: bool):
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
    colors = ["#0ea5e9" if lbl == selected_make else ("#475569" if dark_mode else "#94a3b8") for lbl in labels]

    bg_color = "#0f172a" if dark_mode else "#ffffff"
    fg_color = "#f8fafc" if dark_mode else "#0f172a"
    grid_col = "#334155" if dark_mode else "#cbd5e1"

    plt.style.use("dark_background" if dark_mode else "default")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    bars = ax.barh(labels[::-1], vals[::-1], color=colors[::-1], height=0.6)
    ax.set_title("Estimated Price by Make (Same Specs)", fontsize=11, fontweight="bold", color=fg_color, pad=10)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.grid(axis="x", linestyle=":", color=grid_col, alpha=0.6)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for bar, val in zip(bars, vals[::-1]):
        ax.text(val, bar.get_y() + bar.get_height() / 2, f"  ${val:,.0f}", va="center", fontsize=8.5, color=fg_color)
    plt.tight_layout()
    return fig


def plot_mileage_curve(model, input_df: pd.DataFrame, dark_mode: bool):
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

    bg_color = "#0f172a" if dark_mode else "#ffffff"
    fg_color = "#f8fafc" if dark_mode else "#0f172a"
    sub_fg = "#cbd5e1" if dark_mode else "#334155"
    grid_col = "#334155" if dark_mode else "#cbd5e1"

    plt.style.use("dark_background" if dark_mode else "default")
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    fig.patch.set_facecolor(bg_color)
    ax.set_facecolor(bg_color)
    ax.plot(mileages, preds, color="#0ea5e9", linewidth=2.4, marker="o", markersize=5)
    ax.fill_between(mileages, preds, color="#0ea5e9", alpha=0.14)
    ax.set_title("Price Sensitivity to Mileage", fontsize=11, fontweight="bold", color=fg_color, pad=10)
    ax.set_xlabel("Mileage", color=sub_fg)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"${v:,.0f}"))
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v/1000:.0f}k"))
    ax.grid(True, linestyle=":", color=grid_col, alpha=0.6)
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
            st.session_state[key] = (
                int(parsed)
                if col == "year" and pd.notna(parsed)
                else (float(parsed) if pd.notna(parsed) else float(default_val))
            )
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
# Collapsible Left Navigation Sidebar (Tabs + Theme Switcher)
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
    dark_mode = st.toggle("Dark Mode", value=st.session_state["dark_mode"], key="dark_mode_toggle")
    st.session_state["dark_mode"] = dark_mode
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

apply_theme_css(st.session_state["dark_mode"])

# ==============================================================================
# Full-Width Premium Hero Banner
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

    car_age = (
        int(input_df["car_age"].iloc[0])
        if "car_age" in input_df.columns
        else max(0, REFERENCE_YEAR - int(user_values.get("year", REFERENCE_YEAR)))
    )
    mileage_per_year = (
        float(input_df["mileage_per_year"].iloc[0])
        if "mileage_per_year" in input_df.columns
        else float(user_values.get("mileage", 0.0)) / max(1.0, car_age)
    )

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
            <h3 style="margin:0 0 4px 0;">📊 Waterfall Price Attribution</h3>
            <span style="font-size:13px; opacity:0.8;">Method: {method_used} · Predicted Price: ${prediction:,.0f} · Green increases price · Red decreases price</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    fig = plot_waterfall(base_value, contributions, prediction, st.session_state["dark_mode"], top_n=None)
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
            <h3 style="margin:0 0 4px 0;">📈 Feature Relationships & Sensitivity</h3>
            <span style="font-size:13px; opacity:0.8;">Compare how changing the make or mileage shifts the predicted price using the last predicted specs.</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2)
    with col_a:
        if make_options:
            fig_make = plot_make_comparison(
                model, input_df, make_options, str(user_values.get("make_name", "")), st.session_state["dark_mode"]
            )
            st.pyplot(fig_make, use_container_width=True)
        else:
            st.info("No known make categories were found in the model bundle.")
    with col_b:
        fig_mile = plot_mileage_curve(model, input_df, st.session_state["dark_mode"])
        st.pyplot(fig_mile, use_container_width=True)
