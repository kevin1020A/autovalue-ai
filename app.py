"""AutoVal AI · Premium Edition
Run:  pip install streamlit plotly joblib pandas numpy scikit-learn
      streamlit run app.py
Keep used_car_price_model.joblib in the same folder.
"""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(page_title="AutoVal AI · Premium", page_icon="🚗", layout="wide",
                   initial_sidebar_state="expanded")

HERO = "https://images.unsplash.com/photo-1544636331-e26879cd4d9b?auto=format&fit=crop&w=1800&q=85"
REFERENCE_YEAR = 2022
ENGINEERED = {"car_age", "mileage_per_year"}
REQUIRED = ["year", "mileage", "make_name"]
BAD = ("", "nan", "None", "N/A", "Unknown")

DEFAULTS = {
    "year": 2019, "mileage": 45000.0, "make_name": "Mercedes-Benz", "model_name": "C-Class",
    "body_type": "Sedan", "fuel_type": "Gasoline", "transmission": "Automatic", "wheel_system": "RWD",
    "horsepower": 255.0, "engine_displacement": 2.0, "city_fuel_economy": 24.0,
    "highway_fuel_economy": 35.0, "combine_mpg": 28.0, "fuel_tank_volume": 17.4, "width": 71.6,
    "height": 56.8, "length": 186.8, "wheelbase": 111.8, "back_legroom": 35.2, "front_legroom": 41.7,
    "maximum_seating": 5.0, "franchise_dealer": 1.0, "is_new": 0.0, "owner_count": 1.0,
    "seller_rating": 4.6, "daysonmarket": 32.0, "latitude": 34.05, "longitude": -118.24,
}
NUMERIC_HINTS = set(DEFAULTS) | ENGINEERED

PRESETS = {
    "🏎️ Luxury Sedan": {},
    "🚙 Family SUV": {"make_name": "Toyota", "model_name": "RAV4", "body_type": "SUV", "wheel_system": "AWD",
                      "year": 2020, "mileage": 38000.0, "horsepower": 203.0, "maximum_seating": 5.0},
    "🚗 Economy Hatch": {"make_name": "Honda", "model_name": "Civic", "body_type": "Hatchback",
                         "wheel_system": "FWD", "year": 2017, "mileage": 78000.0, "horsepower": 158.0},
}

for k, v in {"dark": True, "scenarios": [], "touched": set(), "result": None}.items():
    st.session_state.setdefault(k, v)


# ============================== Theme ==============================
def apply_theme(dark: bool):
    t = dict(
        bg="radial-gradient(circle at 85% 0%, #172a46 0%, #0b1220 55%, #060a12 100%)", txt="#e2e8f0",
        side="linear-gradient(180deg,#0e1726,#080d16)", bd="rgba(148,163,184,.16)",
        card="linear-gradient(160deg,rgba(22,35,56,.85),rgba(10,17,30,.94))", sec="rgba(15,23,42,.72)",
        val="#f8fafc", lab="#94a3b8", acc="#38bdf8",
    ) if dark else dict(
        bg="linear-gradient(145deg,#f8fafc,#eef2f6 55%,#e2e8f0)", txt="#0f172a",
        side="linear-gradient(180deg,#fff,#f8fafc)", bd="rgba(15,23,42,.12)",
        card="linear-gradient(160deg,#fff,#f8fafc)", sec="rgba(255,255,255,.92)",
        val="#0f172a", lab="#475569", acc="#0284c7",
    )
    st.markdown(f"""<style>
    .stApp{{background:{t['bg']};color:{t['txt']}}}
    [data-testid="stSidebar"]{{background:{t['side']};border-right:1px solid {t['bd']}}}
    .brand-title{{font-size:23px;font-weight:800;margin:0;color:{t['val']}}}
    .brand-sub{{font-size:11px;font-weight:700;letter-spacing:.9px;color:{t['acc']};margin:3px 0 14px}}
    .hero{{position:relative;height:340px;border-radius:24px;overflow:hidden;border:1px solid {t['bd']};
           box-shadow:0 24px 56px rgba(0,0,0,.28);margin-bottom:22px;background:#0f172a}}
    .hero img{{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;filter:brightness(.8) contrast(1.06)}}
    .hero .ov{{position:absolute;inset:0;display:flex;flex-direction:column;justify-content:flex-end;padding:34px 42px;
               background:linear-gradient(90deg,rgba(6,10,18,.9),rgba(6,10,18,.4) 58%,rgba(6,10,18,.05))}}
    .badge{{width:fit-content;font-size:11px;font-weight:700;letter-spacing:.9px;color:#7dd3fc;
            background:rgba(56,189,248,.16);border:1px solid rgba(56,189,248,.45);padding:5px 13px;border-radius:999px;margin-bottom:10px}}
    .hero h1{{font-size:40px;font-weight:800;margin:0 0 6px;color:#f8fafc}}
    .hero p{{font-size:15px;color:#e2e8f0;margin:0;max-width:640px}}
    .kpi{{background:{t['card']};border:1px solid {t['bd']};border-radius:18px;padding:18px 22px;
          box-shadow:0 12px 28px rgba(0,0,0,.12);height:100%}}
    .kpi .l{{font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:.8px;color:{t['lab']}}}
    .kpi .v{{font-size:30px;font-weight:800;margin:4px 0 0;color:{t['val']}}}
    .kpi .v.a{{color:{t['acc']}}} .kpi .n{{font-size:12px;color:{t['lab']};margin-top:2px}}
    .sec{{background:{t['sec']};border:1px solid {t['bd']};border-radius:16px;padding:14px 20px;margin:6px 0 14px}}
    .deal{{border-radius:14px;padding:12px 18px;margin:12px 0;font-weight:600;border:1px solid {t['bd']}}}
    </style>""", unsafe_allow_html=True)


# ============================== Schema inspection ==============================
@st.cache_resource
def load_bundle(path="used_car_price_model.joblib"):
    raw = joblib.load(path)
    return raw if isinstance(raw, dict) else {"model": raw}


def find_ct(obj):
    if obj is None:
        return None
    if hasattr(obj, "transformers_"):
        return obj
    if hasattr(obj, "named_steps"):
        for s in obj.named_steps.values():
            if hasattr(s, "transformers_"):
                return s
    return None


def column_types(model, bundle):
    num, cat = set(), set()
    for obj in (model, bundle.get("preprocessor")):
        ct = find_ct(obj)
        if ct is None:
            continue
        for name, tr, cols in ct.transformers_:
            if (name == "remainder" and tr == "drop") or cols is None or isinstance(cols, slice):
                continue
            cl = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else [cols]
            s = str(tr).lower()
            is_num = any(k in s for k in ("num", "scaler", "imputer")) and "onehot" not in s and "cat" not in s
            if hasattr(tr, "named_steps"):
                steps = " ".join(tr.named_steps).lower()
                if "onehot" in steps or "encoder" in steps:
                    is_num = False
                elif "scaler" in steps or "imputer" in steps:
                    is_num = True
            (num if is_num else cat).update(cl)
    return num, cat


def known_categories(model, bundle, bg, col):
    for obj in (model, bundle.get("preprocessor")):
        ct = find_ct(obj)
        if ct is None:
            continue
        for _, tr, cols in ct.transformers_:
            cl = list(cols) if isinstance(cols, (list, tuple, np.ndarray, pd.Index)) else []
            if col not in cl:
                continue
            enc = tr
            if hasattr(tr, "named_steps"):
                enc = next((s for s in tr.named_steps.values() if hasattr(s, "categories_")), tr)
            i = cl.index(col)
            if hasattr(enc, "categories_") and i < len(enc.categories_):
                opts = sorted({str(v) for v in enc.categories_[i] if pd.notna(v) and str(v).strip()})
                if opts:
                    return opts
    if isinstance(bg, pd.DataFrame) and col in bg.columns:
        return sorted(v for v in bg[col].dropna().astype(str).unique() if v not in BAD)
    return []


def is_numeric(col, bg, num, cat):
    if col in num and col not in cat:
        return True
    if col in cat and col not in num:
        return False
    if col in NUMERIC_HINTS:
        return True
    if isinstance(bg, pd.DataFrame) and col in bg.columns:
        s = bg[col]
        return pd.api.types.is_numeric_dtype(s) or pd.to_numeric(s, errors="coerce").notna().mean() > 0.8
    return isinstance(DEFAULTS.get(col), (int, float))


def default_for(col, bg, numeric):
    if col in DEFAULTS:
        v = DEFAULTS[col]
        return 1.0 if numeric and isinstance(v, str) else v
    if isinstance(bg, pd.DataFrame) and col in bg.columns:
        if numeric:
            med = pd.to_numeric(bg[col], errors="coerce").median()
            return float(med) if pd.notna(med) and med != 0 else 1.0
        vc = bg[col].dropna().astype(str)
        vc = vc[~vc.isin(BAD)].value_counts()
        return str(vc.index[0]) if len(vc) else "Standard"
    return 1.0 if numeric else "Standard"


def infer_reference_year(bg, fallback=REFERENCE_YEAR):
    """Training used reference_year = max(year). Recover it from background_X (year + car_age)."""
    try:
        if isinstance(bg, pd.DataFrame) and {"year", "car_age"} <= set(bg.columns):
            return int((bg["year"] + bg["car_age"]).mode().iloc[0])
        if isinstance(bg, pd.DataFrame) and "year" in bg.columns:
            return int(bg["year"].max())
    except Exception:
        pass
    return fallback


# ============================== Prediction helpers ==============================
def add_engineered(df: pd.DataFrame) -> pd.DataFrame:
    age = (REFERENCE_YEAR - pd.to_numeric(df["year"], errors="coerce")).clip(lower=0)
    df["car_age"] = age
    df["mileage_per_year"] = pd.to_numeric(df["mileage"], errors="coerce") / (age + 1)  # same as training
    return df


def build_input_df(values, features, bg, num, cat):
    df = add_engineered(pd.DataFrame([dict(values)]))
    if features:
        for c in features:
            if c not in df.columns:
                df[c] = np.nan
        df = df[list(features)]
        for c in features:
            if is_numeric(c, bg, num, cat):
                df[c] = pd.to_numeric(df[c], errors="coerce")
                if df[c].isna().all():
                    df[c] = float(default_for(c, bg, True))
            else:
                df[c] = df[c].astype(str)
                df.loc[df[c].isin(BAD), c] = np.nan
    return df


def safe_predict(model, df):
    try:
        return np.asarray(model.predict(df), dtype=float).reshape(-1)
    except Exception:
        return np.full(len(df), np.nan)


def sweep(model, df, col, values):
    """Batch-predict the current row while varying one column (fast, one model call)."""
    rep = pd.concat([df] * len(values), ignore_index=True)
    rep[col] = list(values)
    if col in ("year", "mileage") and {"car_age", "mileage_per_year"} <= set(rep.columns):
        add_engineered(rep)
    return safe_predict(model, rep)


def contributions(bundle, input_df, prediction, bg, num, cat):
    """Attribution per feature. SHAP for tree models, else order-averaged marginal attribution."""
    model, pre = bundle["model"], bundle.get("preprocessor")
    base_default = float(bundle.get("baseline_price", prediction))
    try:
        import shap
        est = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
        tree = est.__class__.__name__.lower().startswith(
            ("xgb", "lgbm", "catboost", "randomforest", "extratrees", "histgradient"))
        if pre is not None and tree:
            X = pre.transform(input_df)
            names = list(pre.get_feature_names_out()) if hasattr(pre, "get_feature_names_out") else []
            ex = shap.TreeExplainer(est)
            vals = np.asarray(ex.shap_values(X))[0]
            grouped = {c: 0.0 for c in input_df.columns}
            for n, v in zip(names, vals):
                clean = n.split("__")[-1]
                tgt = next((c for c in input_df.columns if clean == c or clean.startswith(c + "_")), clean)
                grouped[tgt] = grouped.get(tgt, 0.0) + float(v)
            return float(np.asarray(ex.expected_value).reshape(-1)[0]), grouped, "SHAP TreeExplainer"
    except Exception:
        pass

    cols = list(input_df.columns)
    ref_vals = {c: default_for(c, bg, is_numeric(c, bg, num, cat)) for c in cols}
    ref = build_input_df(ref_vals, cols, bg, num, cat).iloc[0].to_dict()
    cur = input_df.iloc[0].to_dict()

    def states(order):
        rows, s = [dict(ref)], dict(ref)
        for c in order:
            s = {**s, c: cur[c]}
            rows.append(s)
        return pd.DataFrame(rows)

    fwd, rev = states(cols), states(cols[::-1])
    p_f, p_r = safe_predict(model, fwd), safe_predict(model, rev)
    if np.isnan(p_f).any() or np.isnan(p_r).any():
        return base_default, {c: 0.0 for c in cols}, "Fallback (no attribution)"
    d_f = dict(zip(cols, np.diff(p_f)))
    d_r = dict(zip(cols[::-1], np.diff(p_r)))
    return float(p_f[0]), {c: (d_f[c] + d_r[c]) / 2 for c in cols}, "Order-averaged marginal attribution"


# ============================== Charts ==============================
def style(fig, dark, title, h=420):
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white", height=h, title=dict(text=title, x=0.01),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=20, t=60, b=10),
        font=dict(size=13), hoverlabel=dict(font_size=13))
    return fig


def fig_makes(model, df, makes, sel, dark):
    names = list(dict.fromkeys([sel] + makes[:14]))[:12]
    p = sweep(model, df, "make_name", names)
    d = sorted([(n, v) for n, v in zip(names, p) if not np.isnan(v)], key=lambda t: t[1])
    fig = go.Figure(go.Bar(
        x=[v for _, v in d], y=[n for n, _ in d], orientation="h",
        marker_color=["#0ea5e9" if n == sel else "#64748b" for n, _ in d],
        text=[f"${v:,.0f}" for _, v in d], textposition="outside"))
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    return style(fig, dark, "Estimated Price by Make (same specs)")


def fig_curve(x, y, cur_x, cur_y, title, xlab, dark, fmt=",.0f"):
    fig = go.Figure(go.Scatter(x=x, y=y, mode="lines+markers", fill="tozeroy", line=dict(color="#0ea5e9", width=3),
                               fillcolor="rgba(14,165,233,.12)", name="Estimate"))
    fig.add_trace(go.Scatter(x=[cur_x], y=[cur_y], mode="markers", name="Your car",
                             marker=dict(size=14, color="#f59e0b", line=dict(width=2, color="white"))))
    fig.update_yaxes(tickprefix="$", tickformat=",.0f", rangemode="tozero")
    fig.update_xaxes(title=xlab, tickformat=fmt)
    return style(fig, dark, title)


def fig_range(pred, lo, hi, ask, dark):
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[hi - lo], y=[""], base=[lo], orientation="h", marker_color="rgba(14,165,233,.35)",
                         name="Fair range", hovertemplate=f"${lo:,.0f} – ${hi:,.0f}<extra></extra>"))
    fig.add_vline(x=pred, line=dict(color="#0ea5e9", width=4), annotation_text="Estimate")
    if ask:
        fig.add_vline(x=ask, line=dict(color="#f59e0b", width=3, dash="dash"), annotation_text="Asking",
                      annotation_position="bottom")
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[min(lo, ask or lo) * 0.85, max(hi, ask or hi) * 1.1])
    fig.update_layout(showlegend=False)
    return style(fig, dark, "Fair Price Range", h=190)


# ============================== Load model & state ==============================
try:
    bundle = load_bundle()
except Exception as exc:
    st.error(f"Failed to load used_car_price_model.joblib: {exc}")
    st.stop()

model, features, bg = bundle.get("model"), bundle.get("features"), bundle.get("background_X")
REFERENCE_YEAR = infer_reference_year(bg)
if model is None:
    st.error("Model object was not found inside used_car_price_model.joblib.")
    st.stop()

num_cols, cat_cols = column_types(model, bundle)
active = list(features) if features else list(DEFAULTS)
optional = [f for f in active if f not in REQUIRED and f not in ENGINEERED]
fields = REQUIRED + optional
make_options = known_categories(model, bundle, bg, "make_name")
NUM = {c: is_numeric(c, bg, num_cols, cat_cols) for c in fields}
CAT_OPTS = {c: known_categories(model, bundle, bg, c) for c in fields if not NUM[c]}


def initial(col):
    v = default_for(col, bg, NUM[col])
    if col == "make_name" and make_options and str(v) not in make_options:
        v = "Mercedes-Benz" if "Mercedes-Benz" in make_options else make_options[0]
    if not NUM[col]:
        opts = CAT_OPTS.get(col) or (make_options if col == "make_name" else [])
        if opts and str(v) not in opts:
            mapped = {"1.0": "True", "0.0": "False", "1": "True", "0": "False"}.get(str(v))
            if mapped in opts:
                v = mapped
            else:
                m = default_for(col, bg, False) if col not in DEFAULTS else None
                v = m if m in opts else opts[0]
    if col == "year":
        return int(v)
    return float(v) if NUM[col] else str(v)


def reset_fields(overrides=None):
    st.session_state["touched"] = set(overrides or {})
    for c in fields:
        st.session_state[f"field_{c}"] = initial(c)
    for c, v in (overrides or {}).items():
        k = f"field_{c}"
        if k not in st.session_state:
            continue
        opts = CAT_OPTS.get(c) or (make_options if c == "make_name" else [])
        if not NUM.get(c, True) and opts and str(v) not in opts:
            continue
        st.session_state[k] = int(v) if c == "year" else (float(v) if NUM.get(c, True) else str(v))


for c in fields:
    if f"field_{c}" not in st.session_state:
        st.session_state[f"field_{c}"] = initial(c)
st.session_state.setdefault("asking", 0.0)

# ============================== Sidebar ==============================
with st.sidebar:
    st.markdown('<p class="brand-title">🚘 AutoVal AI</p><p class="brand-sub">PREMIUM · INTELLIGENT VALUATION</p>',
                unsafe_allow_html=True)
    st.markdown("**Quick presets**")
    for name, ov in PRESETS.items():
        st.button(name, use_container_width=True, key=f"pre_{name}", on_click=reset_fields, args=(ov,))
    st.markdown("---")
    st.number_input("💵 Asking price (optional)", min_value=0.0, step=500.0, key="asking",
                    help="Enter a seller's price to get a deal verdict.")
    st.markdown("---")
    st.session_state["dark"] = st.toggle("Dark Mode", value=st.session_state["dark"])
    st.button("↺ Reset all specs", use_container_width=True, on_click=reset_fields)

dark = st.session_state["dark"]
apply_theme(dark)

st.markdown(f"""<div class="hero"><img src="{HERO}" alt="car"/><div class="ov">
<div class="badge">MACHINE LEARNING · EXPLAINABLE VALUATION</div><h1>AutoVal AI</h1>
<p>Used-car price estimation with a fair-price range, deal check, feature impact breakdown and market insights.</p>
</div></div>""", unsafe_allow_html=True)

kpi_box = st.container()
tab_val, tab_xai, tab_mkt, tab_cmp = st.tabs(
    ["💰 Valuation", "🔍 Explain (Waterfall)", "📈 Market Insights", "⚖️ Compare Scenarios"])

# ============================== Helpers for the new flow ==============================
IMPORTANT = {
    "horsepower": "Engine power is one of the strongest price drivers.",
    "engine_displacement": "Engine size places the car in a different class and price range.",
    "body_type": "Sedans, SUVs and pickups are priced very differently.",
    "fuel_type": "Gasoline, diesel, hybrid and electric cars have different prices.",
    "transmission": "Automatic vs manual changes the resale value.",
    "wheel_system": "AWD/4WD cars usually cost more than FWD/RWD.",
    "has_accidents": "Accident history can lower the price noticeably.",
    "owner_count": "More previous owners usually means a lower price.",
}
key_specs = [c for c in IMPORTANT if c in optional]
other_specs = [c for c in optional if c not in key_specs]


def pretty(c):
    return c.replace("_", " ").title()


def fmt_val(v):
    if isinstance(v, (float, np.floating)):
        return "—" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}")
    return str(v)


def touch(col):
    st.session_state["touched"].add(col)


def current_values():
    return {c: st.session_state[f"field_{c}"] for c in fields}


def field(col, help=None):
    k = f"field_{col}"
    kw = dict(key=k, on_change=touch, args=(col,))
    if help:
        kw["help"] = help
    if NUM[col]:
        st.number_input(pretty(col), **kw)
    elif CAT_OPTS.get(col) and len(CAT_OPTS[col]) <= 60:
        if st.session_state[k] not in CAT_OPTS[col]:
            st.session_state[k] = CAT_OPTS[col][0]
        st.selectbox(pretty(col), CAT_OPTS[col], **kw)
    else:
        st.text_input(pretty(col), **kw)


def fig_impacts(contrib, dark, top=8):
    items = sorted(contrib.items(), key=lambda kv: -abs(kv[1]))[:top][::-1]
    fig = go.Figure(go.Bar(
        x=[v for _, v in items], y=[pretty(k) for k, _ in items], orientation="h",
        marker_color=["#10b981" if v >= 0 else "#f43f5e" for _, v in items],
        text=[f"{'+' if v >= 0 else '-'}${abs(v):,.0f}" for _, v in items], textposition="outside", cliponaxis=False))
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", zeroline=True, zerolinewidth=2)
    fig.update_layout(showlegend=False)
    return style(fig, dark, "What moves the price (green = adds, red = removes)", h=max(340, 46 * len(items) + 120))


# ============================== Inputs ==============================
with tab_val:
    st.markdown("### Vehicle details")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Year (Required)", min_value=1950, max_value=2026, step=1, key="field_year")
    c2.number_input("Mileage (Required)", min_value=0.0, max_value=1_000_000.0, step=1000.0, key="field_mileage")
    with c3:
        if make_options:
            if st.session_state["field_make_name"] not in make_options:
                st.session_state["field_make_name"] = initial("make_name")
            st.selectbox("Make (Required)", make_options, key="field_make_name")
        else:
            st.text_input("Make (Required)", key="field_make_name")

    if key_specs:
        st.markdown("#### ⭐ Key specs")
        st.caption("These affect the price the most. Please enter them for an accurate estimate.")
        kc = st.columns(3)
        for i, c in enumerate(key_specs):
            with kc[i % 3]:
                field(c, help=IMPORTANT[c])
                if c not in st.session_state["touched"]:
                    st.caption("⚠️ Default value. Please confirm or change it.")

    if other_specs:
        with st.expander("⚙️ More specs (optional, realistic defaults applied)", expanded=False):
            oc = st.columns(3)
            for i, c in enumerate(other_specs):
                with oc[i % 3]:
                    field(c)

    if st.button("🚀 Predict Price", type="primary", use_container_width=True):
        vals = current_values()
        df_in = build_input_df(vals, features, bg, num_cols, cat_cols)
        p = safe_predict(model, df_in)[0]
        if np.isnan(p):
            st.error("Prediction failed for these inputs. Please check the values.")
        else:
            with st.spinner("Calculating price and feature impacts…"):
                xai = contributions(bundle, df_in, float(p), bg, num_cols, cat_cols)
            st.session_state["result"] = dict(
                prediction=float(p), df=df_in, values=dict(vals), xai=xai,
                missing=[c for c in key_specs if c not in st.session_state["touched"]],
                ask=float(st.session_state["asking"]))

res = st.session_state.get("result")

# ============================== Sidebar: feature impacts ==============================
with st.sidebar:
    st.markdown("---")
    st.markdown("**💲 Feature impact on price**")
    if res is None:
        st.caption("Press Predict to see how much each feature adds or removes.")
    else:
        base_s, contrib_s, _ = res["xai"]
        rows = sorted(contrib_s.items(), key=lambda kv: -abs(kv[1]))

        def row_html(c, v):
            cur = res["df"][c].iloc[0] if c in res["df"].columns else "—"
            colr = "#10b981" if v >= 0 else "#f43f5e"
            return (f'<div style="display:flex;justify-content:space-between;font-size:13px;padding:3px 0">'
                    f'<span>{pretty(c)} <span style="opacity:.55">({fmt_val(cur)})</span></span>'
                    f'<b style="color:{colr}">{"+" if v >= 0 else "-"}${abs(v):,.0f}</b></div>')

        st.markdown("".join(row_html(c, v) for c, v in rows[:12]), unsafe_allow_html=True)
        if len(rows) > 12:
            with st.expander("All features"):
                st.markdown("".join(row_html(c, v) for c, v in rows[12:]), unsafe_allow_html=True)
        st.caption(f"Average price ${base_s:,.0f} → predicted ${res['prediction']:,.0f}")

# ============================== Nothing predicted yet ==============================
if res is None:
    with kpi_box:
        for col, l in zip(st.columns(4), ["Predicted Price", "Selected Make", "Car Age", "Mileage / Year"]):
            col.markdown(f'<div class="kpi"><div class="l">{l}</div><p class="v">—</p>'
                         f'<div class="n">Press Predict</div></div>', unsafe_allow_html=True)
    with tab_val:
        st.info("Fill in the details above, then press **Predict Price**.")
    for t in (tab_xai, tab_mkt, tab_cmp):
        with t:
            st.info("Run a prediction first from the Valuation tab.")
    st.stop()

# ============================== Results (from the last Predict click) ==============================
values, input_df, prediction = res["values"], res["df"], res["prediction"]
base, contrib, method = res["xai"]
ask = res["ask"]
err = float(bundle.get("test_mae") or bundle.get("mae") or prediction * 0.08)
lo, hi = max(0.0, prediction - err), prediction + err
age = int(input_df["car_age"].iloc[0]) if "car_age" in input_df else max(0, REFERENCE_YEAR - int(values["year"]))
mpy = float(input_df["mileage_per_year"].iloc[0]) if "mileage_per_year" in input_df else float(values["mileage"]) / (age + 1)

with kpi_box:
    cards = [
        ("Predicted Price", f"${prediction:,.0f}", f"Range ${lo:,.0f} – ${hi:,.0f}", "a"),
        ("Selected Make", f"{values['make_name']}", f"{values.get('model_name', '')}", ""),
        (f"Car Age (ref. {REFERENCE_YEAR})", f"{age} yrs", "Derived from model year", ""),
        ("Mileage / Year", f"{mpy:,.0f}", "Average annual usage", ""),
    ]
    for col, (l, v, n, a) in zip(st.columns(4), cards):
        col.markdown(f'<div class="kpi"><div class="l">{l}</div><p class="v {a}">{v}</p><div class="n">{n}</div></div>',
                     unsafe_allow_html=True)

with tab_val:
    st.markdown("---")
    if current_values() != values:
        st.info("🔄 You changed some inputs. Press **Predict Price** again to update the results.")
    if res["missing"]:
        names = ", ".join(pretty(c) for c in res["missing"])
        st.warning(f"⚠️ You did not enter: **{names}**. Default values were used, so this estimate may be less "
                   f"accurate. These specs strongly affect the price. Fill them in and press Predict again.")
        with st.expander("Why are these important?"):
            for c in res["missing"]:
                st.markdown(f"- **{pretty(c)}**: {IMPORTANT[c]}")
    if ask > 0:
        diff = (ask - prediction) / prediction * 100
        if ask <= lo:
            msg, bgc = f"🟢 Great deal · asking is {abs(diff):.1f}% below the estimate", "rgba(16,185,129,.18)"
        elif ask <= hi:
            msg, bgc = f"🟡 Fair price · within the expected range ({diff:+.1f}% vs estimate)", "rgba(245,158,11,.18)"
        else:
            msg, bgc = f"🔴 Overpriced · asking is {diff:.1f}% above the estimate", "rgba(244,63,94,.18)"
        st.markdown(f'<div class="deal" style="background:{bgc}">{msg}</div>', unsafe_allow_html=True)
    st.plotly_chart(fig_range(prediction, lo, hi, ask or None, dark), use_container_width=True)
    report = pd.DataFrame([{**values, "predicted_price": round(prediction, 2),
                            "range_low": round(lo, 2), "range_high": round(hi, 2)}])
    st.download_button("⬇️ Download valuation report (CSV)", report.to_csv(index=False).encode("utf-8"),
                       file_name="autoval_report.csv", mime="text/csv", use_container_width=True)

# ============================== Explain tab ==============================
with tab_xai:
    st.markdown(f'<div class="sec"><b>🔍 Why ${prediction:,.0f}?</b><br><span style="font-size:13px;opacity:.8">'
                f'The average car in the data costs ${base:,.0f}. Each bar shows how much one feature adds or '
                f'removes for <b>your</b> car. The full list is also in the left sidebar.</span></div>',
                unsafe_allow_html=True)
    st.plotly_chart(fig_impacts(contrib, dark), use_container_width=True)
    rows = []
    for f, v in contrib.items():
        cur = input_df[f].iloc[0] if f in input_df.columns else "—"
        rows.append({"Feature": pretty(f), "Current Value": fmt_val(cur), "Impact ($)": round(float(v), 2),
                     "Effect": "↑ Increases" if v >= 0 else "↓ Decreases"})
    tbl = pd.DataFrame(rows).sort_values("Impact ($)", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    with st.expander("Full table"):
        st.dataframe(tbl, use_container_width=True, hide_index=True)
    st.download_button("⬇️ Download impacts (CSV)", tbl.to_csv(index=False).encode("utf-8"),
                       file_name="autoval_impacts.csv", mime="text/csv")

# ============================== Market insights tab ==============================
with tab_mkt:
    st.markdown('<div class="sec"><b>📈 Market insights</b><br><span style="font-size:13px;opacity:.8">'
                'Each chart re-estimates your car while changing one thing. The orange dot is your car.</span></div>',
                unsafe_allow_html=True)
    a, b = st.columns(2)
    with a:
        if make_options:
            st.plotly_chart(fig_makes(model, input_df, make_options, str(values["make_name"]), dark), use_container_width=True)
        else:
            st.info("No known make categories were found in the model bundle.")
    with b:
        ms = np.linspace(0, 200000, 25)
        st.plotly_chart(fig_curve(ms, sweep(model, input_df, "mileage", ms), float(values["mileage"]), prediction,
                                  "Price vs Mileage", "Mileage", dark, fmt="~s"), use_container_width=True)
    ys = np.arange(2005, 2027)
    st.plotly_chart(fig_curve(ys, sweep(model, input_df, "year", ys), int(values["year"]), prediction,
                              "Price vs Model Year", "Model year", dark, fmt="d"), use_container_width=True)

# ============================== Compare scenarios tab ==============================
with tab_cmp:
    st.markdown("### Compare up to 5 saved scenarios")
    st.caption("Saves the last predicted car. Change specs, press Predict, then save again.")
    n1, n2 = st.columns([3, 1])
    label = n1.text_input("Scenario name", value=f"{values['make_name']} {int(values['year'])}", label_visibility="collapsed")
    if n2.button("➕ Save last prediction", use_container_width=True):
        if len(st.session_state["scenarios"]) >= 5:
            st.warning("Maximum of 5 scenarios. Clear some first.")
        else:
            st.session_state["scenarios"].append({"Scenario": label, "Make": values["make_name"],
                                                  "Year": int(values["year"]), "Mileage": float(values["mileage"]),
                                                  "Price": round(prediction, 0)})
    sc = st.session_state["scenarios"]
    if sc:
        df_sc = pd.DataFrame(sc)
        fig = go.Figure(go.Bar(x=df_sc["Scenario"], y=df_sc["Price"], marker_color="#0ea5e9",
                               text=[f"${p:,.0f}" for p in df_sc["Price"]], textposition="outside"))
        fig.update_yaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(style(fig, dark, "Scenario Comparison", h=380), use_container_width=True)
        st.dataframe(df_sc, use_container_width=True, hide_index=True)
        if st.button("🗑️ Clear scenarios"):
            st.session_state["scenarios"] = []
            st.rerun()
    else:
        st.info("No saved scenarios yet.")
