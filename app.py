import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="AUTOVALUE AI", page_icon="🚘", layout="wide")
MODEL_PATH = Path(__file__).with_name("used_car_price_model.joblib")
REFERENCE_YEAR = 2022  # Same upper year used in the notebook's cleaning/feature engineering.

st.markdown(r"""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@400;500;600;700&display=swap');
:root{--bg:#080b10;--panel:#121923;--muted:#9aa6b5;--orange:#ff6b35}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:#f4f7fb}
.stApp{background:radial-gradient(circle at 82% 5%,rgba(255,107,53,.14),transparent 27%),radial-gradient(circle at 5% 35%,rgba(42,89,135,.12),transparent 28%),#080b10}
#MainMenu,footer,header{visibility:hidden}.block-container{max-width:1280px;padding-top:1.5rem}
.brand{font:700 1.1rem 'Space Grotesk';letter-spacing:.2em;color:#fff}.brand span{color:var(--orange)}
.pill{float:right;border:1px solid rgba(255,107,53,.4);border-radius:30px;padding:7px 13px;color:#ffb28e;font-size:.72rem;letter-spacing:.12em;text-transform:uppercase}
.hero{border:1px solid rgba(255,255,255,.1);border-radius:26px;padding:55px 48px;min-height:330px;background:linear-gradient(90deg,rgba(5,8,13,.98),rgba(5,8,13,.82) 48%,rgba(5,8,13,.24)),url('https://images.unsplash.com/photo-1492144534655-ae79c964c9d7?auto=format&fit=crop&w=1800&q=85') center 58%/cover;box-shadow:0 24px 70px #0007}
.kicker{color:#ff9b68;text-transform:uppercase;letter-spacing:.2em;font-size:.72rem;font-weight:700;margin-bottom:14px}
.hero h1{font:700 clamp(2.6rem,5vw,4.8rem)/.98 'Space Grotesk';letter-spacing:-.055em;margin:0;color:#fff}.hero h1 em{font-style:normal;color:var(--orange)}
.hero p{color:#c1cad4;max-width:510px;line-height:1.7;margin-top:20px}
.section-title{font:700 1.8rem 'Space Grotesk';letter-spacing:-.035em;margin:0 0 5px}.muted{color:var(--muted)}
.panel{background:linear-gradient(145deg,#17202b,#0e141d);border:1px solid rgba(255,255,255,.09);border-radius:20px;padding:22px}
.panel-label{color:#9aa6b5;font-size:.72rem;letter-spacing:.14em;text-transform:uppercase}.panel-value{font:700 1.4rem 'Space Grotesk';margin-top:8px;color:#fff}
div[data-testid="stForm"]{background:linear-gradient(145deg,#151d28,#0e141c);border:1px solid rgba(255,255,255,.1);border-radius:22px;padding:24px}
.stTextInput input,.stNumberInput input,.stSelectbox div[data-baseweb="select"]{background:#0b1017!important;color:#fff!important;border-radius:11px!important}
label{color:#dce3eb!important;font-weight:600!important}
.stButton>button,div[data-testid="stFormSubmitButton"]>button{background:linear-gradient(90deg,#ff6b35,#ff9958)!important;color:#10151b!important;border:0!important;border-radius:11px!important;font-weight:800!important;min-height:3rem}
.price{border:1px solid rgba(255,107,53,.4);border-radius:22px;padding:28px;background:linear-gradient(130deg,rgba(255,107,53,.2),rgba(255,155,84,.035))}
.price small{color:#ffb28e;letter-spacing:.16em;text-transform:uppercase;font-weight:700}.price strong{display:block;font:700 clamp(2.5rem,5vw,4rem) 'Space Grotesk';margin:8px 0;color:white}
hr{border-color:rgba(255,255,255,.1)!important}.footer{text-align:center;color:#697687;font-size:.75rem;padding:30px 0}
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_model(path):
    return joblib.load(path)

if not MODEL_PATH.exists():
    st.error("Model file not found. Put used_car_price_model.joblib in the same folder as app.py.")
    st.stop()
try:
    bundle = load_model(str(MODEL_PATH))
    model = bundle["model"]
    features = list(bundle["features"])
except Exception as exc:
    st.error(f"Could not load model bundle: {exc}")
    st.stop()

# Read numeric/categorical columns from the fitted preprocessing step.
numeric, categorical = [], []
try:
    pre = model.named_steps["preprocessor"]
    for name, transformer, cols in pre.transformers_:
        if name == "num": numeric = list(cols)
        elif name == "cat": categorical = list(cols)
except Exception:
    pass
if not numeric and not categorical:
    numeric_guess = {"year","mileage","horsepower","engine_displacement","city_fuel_economy","highway_fuel_economy","fuel_tank_volume","seller_rating","owner_count","latitude","longitude","length","width","height","wheelbase","back_legroom","front_legroom","maximum_seating","car_age","mileage_per_year"}
    numeric = [x for x in features if x in numeric_guess]
    categorical = [x for x in features if x not in numeric]

engineered = {"car_age", "mileage_per_year"}
inputs = [x for x in features if x not in engineered]
labels = {"year":"Model year","mileage":"Mileage (miles)","make_name":"Manufacturer","body_type":"Body type","fuel_type":"Fuel type","transmission":"Transmission","wheel_system":"Drivetrain","engine_type":"Engine type","horsepower":"Horsepower","engine_displacement":"Engine displacement","city_fuel_economy":"City fuel economy","highway_fuel_economy":"Highway fuel economy","seller_rating":"Seller rating","owner_count":"Number of owners","is_new":"New vehicle","has_accidents":"Accident history"}

left,right=st.columns([3,1])
with left: st.markdown('<div class="brand">AUTO<span>VALUE</span> AI</div>',unsafe_allow_html=True)
with right: st.markdown('<div class="pill">Intelligent valuation</div>',unsafe_allow_html=True)
st.markdown('''<div class="hero"><div class="kicker">Next-generation automotive intelligence</div><h1>Know what your<br>car is <em>really worth.</em></h1><p>Make smarter decisions with a machine-learning price estimate built from real used-car listing data.</p></div>''',unsafe_allow_html=True)
st.write("")
c1,c2,c3=st.columns(3)
with c1: st.markdown('<div class="panel"><div class="panel-label">Technology</div><div class="panel-value">Machine Learning</div><div class="muted">A trained regression pipeline</div></div>',unsafe_allow_html=True)
with c2: st.markdown('<div class="panel"><div class="panel-label">Use case</div><div class="panel-value">Used Cars</div><div class="muted">US listing-price data</div></div>',unsafe_allow_html=True)
with c3: st.markdown(f'<div class="panel"><div class="panel-label">Selected model</div><div class="panel-value">{bundle.get("model_name","Final model")}</div><div class="muted">Selected using validation results</div></div>',unsafe_allow_html=True)
st.write("")
st.markdown('<div class="kicker">01 / Vehicle details</div><div class="section-title">Build your car profile</div><p class="muted">Enter the required details. Leave specifications blank if you do not know them.</p>',unsafe_allow_html=True)
required=[x for x in ["year","mileage","make_name"] if x in inputs]
optional=[x for x in inputs if x not in required]
values={}
with st.form("vehicle_form"):
    st.markdown("#### Essential information")
    cols=st.columns(max(1,len(required)))
    for i,f in enumerate(required):
        with cols[i]:
            label=labels.get(f,f.replace("_"," ").title())
            if f in numeric:
                values[f]=st.number_input(label,min_value=0.0,max_value=2030.0 if f=="year" else 500000.0,value=2020.0 if f=="year" else 50000.0,step=1.0)
            else:
                values[f]=st.text_input(label,placeholder="e.g. Toyota")
    with st.expander("＋ More vehicle specifications",expanded=True):
        more=st.columns(3)
        for i,f in enumerate(optional):
            with more[i%3]:
                values[f]=st.text_input(labels.get(f,f.replace("_"," ").title()),placeholder="Optional — leave blank",key=f)
    submitted=st.form_submit_button("✦  ESTIMATE VEHICLE VALUE",use_container_width=True)

if submitted:
    row={}; errors=[]
    for f in inputs:
        raw=values.get(f,"")
        if f in numeric:
            if isinstance(raw,(int,float,np.number)): row[f]=float(raw)
            elif str(raw).strip()=="": row[f]=np.nan
            else:
                try: row[f]=float(str(raw).replace(",","").strip())
                except ValueError: errors.append(f"{labels.get(f,f)} must be a number.")
        else: row[f]=np.nan if str(raw).strip()=="" else str(raw).strip()
    if "make_name" in row and (pd.isna(row["make_name"]) or not str(row["make_name"]).strip()): errors.append("Please enter the vehicle manufacturer.")
    if "year" in row and not (1950<=float(row["year"])<=REFERENCE_YEAR): errors.append(f"Model year must be between 1950 and {REFERENCE_YEAR}.")
    if "mileage" in row and float(row["mileage"])<0: errors.append("Mileage cannot be negative.")
    if errors:
        for e in errors: st.error(e)
    else:
        if "car_age" in features: row["car_age"]=max(0,REFERENCE_YEAR-float(row.get("year",REFERENCE_YEAR)))
        if "mileage_per_year" in features:
            mil=row.get("mileage",np.nan); age=row.get("car_age",0)
            row["mileage_per_year"]=float(mil)/(float(age)+1) if pd.notna(mil) else np.nan
        frame=pd.DataFrame([[row.get(f,np.nan) for f in features]],columns=features)
        try:
            price=float(model.predict(frame)[0])
            if not math.isfinite(price): raise ValueError("Model returned an invalid value")
            st.write("")
            st.markdown('<div class="kicker">02 / Your valuation</div><div class="section-title">Your estimated market value</div>',unsafe_allow_html=True)
            st.markdown(f'<div class="price"><small>Estimated listing price</small><strong>${price:,.0f}</strong><span class="muted">Model estimate based on patterns in the training data — not a guaranteed sale price or formal appraisal.</span></div>',unsafe_allow_html=True)
            st.write("")
            st.markdown('<div class="kicker">03 / Model transparency</div><div class="section-title">Performance snapshot</div>',unsafe_allow_html=True)
            a,b,c=st.columns(3)
            mae=bundle.get("test_mae"); rmse=bundle.get("test_rmse"); r2=bundle.get("test_r2")
            a.metric("Test MAE",f"${float(mae):,.0f}" if mae is not None else "N/A")
            b.metric("Test RMSE",f"${float(rmse):,.0f}" if rmse is not None else "N/A")
            c.metric("Test R²",f"{float(r2):.3f}" if r2 is not None else "N/A")
            st.caption("These are overall held-out test metrics, not a confidence interval for this individual car.")
            with st.expander("View submitted vehicle profile"):
                st.dataframe(pd.DataFrame([{"Specification":labels.get(k,k.replace("_"," ").title()),"Value":"Not provided" if pd.isna(v) else v} for k,v in row.items() if k not in engineered]),use_container_width=True,hide_index=True)
        except Exception as exc:
            st.error(f"Prediction failed: {exc}")
            st.info("Confirm that this model file was saved by the final version of your Colab notebook.")

st.markdown('<div class="footer">AUTOVALUE AI · USED CAR PRICE INTELLIGENCE<br>Estimates are informational and depend on training-data coverage.</div>',unsafe_allow_html=True)
