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

st.set_page_config(
    page_title="AutoVal AI · Premium",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded",
)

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


def infer_reference_year(bg, fallback=REFERENCE_YEAR):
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
    df["mileage_per_year"] = pd.to_numeric(df["mileage"], errors="coerce") / (age + 1)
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
            else:
                df[c] = df[c].astype(str)
                df.loc[df[c].isin(BAD), c] = np.nan
    return df


def safe_predict(model, df):
    try:
        return np.asarray(model.predict(df), dtype=float).reshape(-1)
    except Exception:
        return np.full(len(df), np.nan)


def contributions(bundle, input_df, prediction, bg, num, cat, order=None):
    """Cumulative step-by-step build-up (used for Waterfall with Baseline)."""
    model = bundle["model"]
    cols = list(input_df.columns)
    cur = input_df.iloc[0].to_dict()

    groups, used = [], set()
    for main, derived in (("year", "car_age"), ("mileage", "mileage_per_year")):
        if main in cols and derived in cols:
            groups.append((main, [main, derived]))
            used |= {main, derived}
    groups += [(c, [c]) for c in cols if c not in used]
    rank = {c: i for i, c in enumerate(order or [])}
    groups.sort(key=lambda g: rank.get(g[0], 10 ** 6))

    def entered(g):
        v = cur[g[0]]
        return not (v is None or (not isinstance(v, str) and pd.isna(v)))

    steps = [g for g in groups if entered(g)]
    state = {c: np.nan for c in cols}
    rows = [dict(state)]
    for g in steps:
        for c in g[1]:
            state[c] = cur[c]
        rows.append(dict(state))
    df = pd.DataFrame(rows)[cols]
    for c in cols:
        if is_numeric(c, bg, num, cat):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = df[c].map(lambda x: str(x) if pd.notna(x) else np.nan)

    preds = safe_predict(model, df)
    if np.isnan(preds).any():
        return float(bundle.get("baseline_price", prediction)), {g[0]: 0.0 for g in groups}, "Fallback (no attribution)"
    contrib = {g[0]: 0.0 for g in groups}
    for g, d in zip(steps, np.diff(preds)):
        contrib[g[0]] = float(d)
    return float(preds[0]), contrib, "Step-by-step build-up"


def standalone_contributions(bundle, input_df, prediction, bg, num, cat, order=None):
    """Leave-one-out impact: how much each feature ALONE changes the predicted price."""
    model = bundle["model"]
    cols = list(input_df.columns)
    cur = input_df.iloc[0].to_dict()

    groups, used = [], set()
    for main, derived in (("year", "car_age"), ("mileage", "mileage_per_year")):
        if main in cols and derived in cols:
            groups.append((main, [main, derived]))
            used |= {main, derived}
    groups += [(c, [c]) for c in cols if c not in used]
    rank = {c: i for i, c in enumerate(order or [])}
    groups.sort(key=lambda g: rank.get(g[0], 10 ** 6))

    def entered(g):
        v = cur[g[0]]
        return not (v is None or (not isinstance(v, str) and pd.isna(v)))

    active_groups = [g for g in groups if entered(g)]
    rows = []
    for g in active_groups:
        row = dict(cur)
        for c in g[1]:
            row[c] = np.nan
        rows.append(row)

    contrib = {g[0]: 0.0 for g in groups}
    if not rows:
        return contrib

    df = pd.DataFrame(rows)[cols]
    for c in cols:
        if is_numeric(c, bg, num, cat):
            df[c] = pd.to_numeric(df[c], errors="coerce")
        else:
            df[c] = df[c].map(lambda x: str(x) if pd.notna(x) else np.nan)

    preds_without = safe_predict(model, df)
    for g, p_without in zip(active_groups, preds_without):
        if np.isfinite(p_without):
            contrib[g[0]] = float(prediction - p_without)
    return contrib


# ============================== Charts ==============================
def style(fig, dark, title, h=420):
    fig.update_layout(
        template="plotly_dark" if dark else "plotly_white", height=h, title=dict(text=title, x=0.01),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=20, t=60, b=10),
        font=dict(size=13), hoverlabel=dict(font_size=13))
    return fig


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
    return None


def reset_fields(overrides=None):
    st.session_state["touched"] = set(overrides or {})
    st.session_state["result"] = None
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
    if f"field_{c}" in st.session_state:
        st.session_state[f"field_{c}"] = st.session_state[f"field_{c}"]
for c in fields:
    if f"field_{c}" not in st.session_state:
        st.session_state[f"field_{c}"] = initial(c)

# ============================== Sidebar (3 pages only) ==============================
PAGES = ["💰 Predict Price", "🔍 Explainable AI · Graph", "📋 Explainable AI · Feature Table"]
with st.sidebar:
    st.markdown('<p class="brand-title">🚘 AutoVal AI</p><p class="brand-sub">INTELLIGENT CAR VALUATION</p>',
                unsafe_allow_html=True)
    page = st.radio("Workspace", PAGES, label_visibility="collapsed")
    st.markdown("---")
    st.session_state["dark"] = st.toggle("Dark Mode", value=st.session_state["dark"])
    st.button("↺ Reset all specs", width="stretch", on_click=reset_fields)

dark = st.session_state["dark"]
apply_theme(dark)

st.markdown(f"""<div class="hero"><img src="{HERO}" alt="car"/><div class="ov">
<div class="badge">MACHINE LEARNING · EXPLAINABLE VALUATION</div><h1>AutoVal AI</h1>
<p>Enter the car details, get the predicted price, then see exactly which features pushed it up or down.</p>
</div></div>""", unsafe_allow_html=True)

# ============================== Helpers ==============================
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
        if not np.isnan(v) and 1900 <= v <= 2100 and float(v).is_integer():
            return f"{int(v)}"
        return "—" if np.isnan(v) else (f"{v:,.0f}" if abs(v) >= 100 else f"{v:,.1f}")
    return str(v)


def build_hint(col):
    if not (isinstance(bg, pd.DataFrame) and col in bg.columns):
        return ""
    if NUM.get(col, True):
        x = pd.to_numeric(bg[col], errors="coerce").dropna()
        if x.empty:
            return ""
        lo, hi = x.quantile([0.05, 0.95])
        return f"💡 Most cars: {fmt_val(float(lo))} – {fmt_val(float(hi))}"
    vc = bg[col].dropna().astype(str)
    vc = vc[~vc.isin(BAD)].value_counts()
    return f"💡 Most common: {', '.join(vc.index[:3])}" if len(vc) else ""


HINTS = {c: build_hint(c) for c in fields}


def money(v):
    return f"{'+' if v >= 0 else '-'}${abs(v):,.0f}"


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
        st.number_input(pretty(col), value=None, placeholder="Not entered", **kw)
    elif CAT_OPTS.get(col) and len(CAT_OPTS[col]) <= 60:
        if st.session_state[k] not in CAT_OPTS[col]:
            st.session_state[k] = None
        st.selectbox(pretty(col), CAT_OPTS[col], index=None, placeholder="Not selected", **kw)
    else:
        st.text_input(pretty(col), **kw)
    if HINTS.get(col):
        st.caption(HINTS[col])


def model_info():
    est = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    name = bundle.get("model_name") or est.__class__.__name__
    r2 = bundle.get("test_r2")
    return str(name), (float(r2) if r2 is not None else None)


def fig_waterfall_with_baseline(base, contrib, pred, input_df, dark):
    """Full Waterfall: starts at Baseline and shows ALL features ending at the exact final price."""
    labels = ["Starting price (avg car)"]
    deltas = []
    for f, v in contrib.items():
        cur = input_df[f].iloc[0] if f in input_df.columns else np.nan
        val_txt = "not entered" if (not isinstance(cur, str) and pd.isna(cur)) else fmt_val(cur)
        labels.append(f"{pretty(f)} = {val_txt}")
        deltas.append(float(v))
    labels.append("Final predicted price")

    starts, widths, colors, texts, path, run = [0.0], [base], ["#64748b"], [f"${base:,.0f}"], [base], base
    for d in deltas:
        starts.append(run if d >= 0 else run + d)
        widths.append(abs(d))
        colors.append("#10b981" if d >= 0 else "#f43f5e")
        texts.append(f"{money(d)}  →  ${run + d:,.0f}" if abs(d) >= 0.5 else f"no effect  →  ${run:,.0f}")
        run += d
        path.append(run)

    starts.append(0.0)
    widths.append(pred)
    colors.append("#0ea5e9")
    texts.append(f"${pred:,.0f}")
    path.append(pred)

    span = max(path) - min(path) or max(path) * 0.1
    x0, x1 = max(0, min(path) - 0.25 * span), max(path) + 0.55 * span

    fig = go.Figure(
        go.Bar(
            x=widths, base=starts, y=labels, orientation="h",
            marker_color=colors, text=texts, textposition="outside",
            cliponaxis=False, textfont=dict(size=13), width=0.62,
        )
    )
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=13))
    fig.update_xaxes(range=[x0, x1], tickprefix="$", tickformat=",.0f", showgrid=True)
    fig.update_layout(showlegend=False)
    return style(fig, dark, f"How every feature builds up to ${pred:,.0f}",
                 h=max(500, 40 * len(labels) + 120))


def fig_standalone(standalone_contrib, pred, input_df, dark):
    """Standalone leave-one-out chart: shows how much each feature ALONE adds/removes (no baseline bar)."""
    items = []
    for f, v in standalone_contrib.items():
        cur = input_df[f].iloc[0] if f in input_df.columns else np.nan
        if not isinstance(cur, str) and pd.isna(cur):
            continue
        items.append((f, cur, float(v)))

    items.sort(key=lambda x: abs(x[2]), reverse=True)
    labels = [f"{pretty(f)} = {fmt_val(cur)}" for f, cur, _ in items] or ["No features entered"]
    deltas = [v for _, _, v in items] or [0.0]
    colors = ["#10b981" if d >= 0 else "#f43f5e" for d in deltas]
    texts = ["no effect" if abs(d) < 0.5 else f"{money(d)}" for d in deltas]

    max_abs = max((abs(d) for d in deltas), default=1.0) or 1.0
    pad = max_abs * 0.30

    fig = go.Figure(
        go.Bar(
            x=deltas, y=labels, orientation="h",
            marker_color=colors, text=texts, textposition="outside",
            cliponaxis=False, textfont=dict(size=14), width=0.62,
        )
    )
    fig.add_vline(x=0, line_width=1.6, line_dash="dash", line_color="#94a3b8")
    fig.update_yaxes(autorange="reversed", tickfont=dict(size=14))
    fig.update_xaxes(
        range=[-max_abs - pad, max_abs + pad],
        tickprefix="$", tickformat=",.0f", showgrid=True, zeroline=False,
    )
    fig.update_layout(showlegend=False)
    return style(fig, dark, f"Standalone effect of each feature (Final price: ${pred:,.0f})",
                 h=max(420, 44 * len(labels) + 120))


res = st.session_state.get("result")

# ============================== Page 1: Predict ==============================
if page == PAGES[0]:
    st.markdown("### Vehicle details")
    c1, c2, c3 = st.columns(3)
    c1.number_input("Year (Required)", min_value=1950, max_value=2026, step=1, value=None, placeholder="e.g. 2019", key="field_year")
    c1.caption(HINTS.get("year", ""))
    c2.number_input("Mileage (Required)", min_value=0.0, max_value=1_000_000.0, step=1000.0, value=None, placeholder="e.g. 45000", key="field_mileage")
    c2.caption(HINTS.get("mileage", ""))
    with c3:
        if make_options:
            if st.session_state["field_make_name"] not in make_options:
                st.session_state["field_make_name"] = None
            st.selectbox("Make (Required)", make_options, index=None, placeholder="Select make", key="field_make_name")
            st.caption(HINTS.get("make_name", ""))
        else:
            st.text_input("Make (Required)", key="field_make_name")

    if key_specs:
        st.markdown("#### ⭐ Key specs")
        st.caption("These affect the price the most. If you leave one empty, the model assumes a typical value for it.")
        kc = st.columns(3)
        for i, c in enumerate(key_specs):
            with kc[i % 3]:
                field(c, help=IMPORTANT[c])
                if st.session_state.get(f"field_{c}") in (None, ""):
                    st.caption("⚠️ Not entered yet")

    if other_specs:
        with st.expander("⚙️ More specs (optional, leave empty if unknown)", expanded=False):
            oc = st.columns(3)
            for i, c in enumerate(other_specs):
                with oc[i % 3]:
                    field(c)

    if st.button("🚀 Predict Price", type="primary", width="stretch"):
        vals = current_values()
        req_missing = [pretty(c) for c in REQUIRED if vals.get(c) in (None, "")]
        if req_missing:
            st.error(f"Please enter: **{', '.join(req_missing)}** before predicting.")
            st.stop()
        df_in = build_input_df(vals, features, bg, num_cols, cat_cols)
        p = safe_predict(model, df_in)[0]
        if np.isnan(p):
            st.error("Prediction failed for these inputs. Please check the values.")
        else:
            with st.spinner("Calculating…"):
                order = REQUIRED + key_specs + other_specs
                xai = contributions(bundle, df_in, float(p), bg, num_cols, cat_cols, order=order)
                standalone = standalone_contributions(bundle, df_in, float(p), bg, num_cols, cat_cols, order=order)
            res = st.session_state["result"] = dict(
                prediction=float(p), df=df_in, values=dict(vals), xai=xai, standalone=standalone,
                missing=[c for c in key_specs if vals.get(c) in (None, "")])

    st.markdown("---")
    if res is None:
        st.info("Fill in the details above, then press **Predict Price**.")
    else:
        if current_values() != res["values"]:
            st.info("🔄 You changed some inputs. Press **Predict Price** again to update the result.")
        name, r2 = model_info()
        r2_txt = f" · R² = {r2:.3f}" if r2 is not None else ""
        st.markdown(f'<div class="kpi"><div class="l">Predicted Price</div>'
                    f'<p class="v a" style="font-size:44px">${res["prediction"]:,.0f}</p>'
                    f'<div class="n">Model: {name}{r2_txt}</div></div>', unsafe_allow_html=True)
        if res["missing"]:
            names = ", ".join(pretty(c) for c in res["missing"])
            st.warning(f"⚠️ You did not enter: **{names}**. These were left empty, so the model assumed typical values and the estimate may be "
                       f"less accurate. Fill them in and press Predict again.")
            with st.expander("Why are these important?"):
                for c in res["missing"]:
                    st.markdown(f"- **{pretty(c)}**: {IMPORTANT[c]}")

# ============================== Page 2: Explainable AI graph ==============================
elif page == PAGES[1]:
    if res is None:
        st.info("Run a prediction first from **Predict Price**.")
        st.stop()
    base, contrib, method = res["xai"]
    standalone = res.get("standalone", {})

    mode = st.radio(
        "Chart mode",
        ["Standalone impact (each feature alone)", "Cumulative Waterfall (with Baseline)"],
        horizontal=True,
    )

    if mode == "Standalone impact (each feature alone)":
        st.markdown(
            '<div class="sec"><b>🔍 Standalone effect of each feature</b><br>'
            '<span style="font-size:13px;opacity:.8">Each bar shows how much that single detail alone '
            'raises (<span style="color:#10b981">green</span>) or lowers (<span style="color:#f43f5e">red</span>) '
            'the predicted price compared to leaving it empty. Order of fields does not affect these numbers.</span></div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig_standalone(standalone, res["prediction"], res["df"], dark), width="stretch")
        st.caption(f"No starting baseline bar is shown. Final predicted price for this car is ${res['prediction']:,.0f}.")
    else:
        st.markdown(
            '<div class="sec"><b>🔍 How every feature builds up to the final price</b><br>'
            '<span style="font-size:13px;opacity:.8">Starts from the average baseline price, then adds every feature '
            'step by step (<span style="color:#10b981">green</span> = raised, '
            '<span style="color:#f43f5e">red</span> = lowered) until it reaches the final price.</span></div>',
            unsafe_allow_html=True,
        )
        st.plotly_chart(fig_waterfall_with_baseline(base, contrib, res["prediction"], res["df"], dark), width="stretch")
        st.caption("All features are shown in the same order as the form, ending at the exact predicted price.")

# ============================== Page 3: Feature table ==============================
else:
    if res is None:
        st.info("Run a prediction first from **Predict Price**.")
        st.stop()
    base, contrib, method = res["xai"]
    standalone = res.get("standalone", {})
    input_df, pred = res["df"], res["prediction"]
    rows = []
    for f, v in contrib.items():
        s_val = standalone.get(f, 0.0)
        cur = input_df[f].iloc[0] if f in input_df.columns else "—"
        if not isinstance(cur, str) and pd.isna(cur):
            direction, cum_txt, solo_txt = "— Not entered", "—", "—"
        else:
            direction = "— No effect" if abs(s_val) < 0.5 else ("↑ Increases" if s_val > 0 else "↓ Decreases")
            cum_txt = "$0" if abs(v) < 0.5 else money(v)
            solo_txt = "$0" if abs(s_val) < 0.5 else money(s_val)
        rows.append({
            "Feature": pretty(f),
            "Your value": fmt_val(cur),
            "Direction": direction,
            "Standalone effect (alone)": solo_txt,
            "Cumulative effect (Waterfall)": cum_txt,
            "_num": round(float(s_val), 2),
        })
    tbl = pd.DataFrame(rows)
    m1, m2, m3 = st.columns(3)
    m1.metric("Starting price (avg car)", f"${base:,.0f}")
    m2.metric("Total cumulative effect", money(sum(contrib.values())))
    m3.metric("Predicted price", f"${pred:,.0f}")
    st.markdown("#### Every feature and its effect")
    st.dataframe(tbl.drop(columns="_num"), width="stretch", hide_index=True)
    csv = tbl.rename(columns={"_num": "Standalone effect ($, number)"})
    st.download_button("⬇️ Download table (CSV)", csv.to_csv(index=False).encode("utf-8"),
                       file_name="autoval_feature_impacts.csv", mime="text/csv")
