"""Deep Learning Lab page for AutoVal AI.
Needs used_car_nn_ensemble.joblib (created by nn_training_cell.py in the notebook)."""
import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

NN_PATH = "used_car_nn_ensemble.joblib"


@st.cache_resource
def load_nn(path=NN_PATH):
    try:
        return joblib.load(path)
    except FileNotFoundError:
        return None
    except Exception as exc:  # version mismatch, corrupt file...
        return {"error": str(exc)}


def ensemble_predict(models, df):
    """Rows = networks, columns = cars."""
    return np.vstack([np.asarray(m.predict(df), dtype=float).reshape(-1) for m in models])


def sweep_frame(df, col, values, add_engineered):
    rep = pd.concat([df] * len(values), ignore_index=True)
    rep[col] = list(values)
    if col in ("year", "mileage") and {"car_age", "mileage_per_year"} <= set(rep.columns):
        add_engineered(rep)
    return rep


def _verdict(gap):
    if gap <= 7:
        return "🟢 Strong agreement", "Two very different kinds of models give almost the same price, so this estimate is more trustworthy.", "rgba(16,185,129,.18)"
    if gap <= 15:
        return "🟡 Moderate agreement", "The two models are fairly close. Use the range as a guide.", "rgba(245,158,11,.18)"
    return "🔴 The models disagree", "The two models see this car differently. Treat the price with caution and double-check the details.", "rgba(244,63,94,.18)"


def render(res, bundle, bg, dark, style, add_engineered, safe_predict, model_info, ref_year):
    st.markdown(
        '<div class="sec"><b>🧠 Deep Learning Lab</b><br><span style="font-size:13px;opacity:.8">'
        'A second opinion from a <b>neural network ensemble</b> (5 networks, 3 hidden layers each). '
        'If independent models agree, you can trust the price more. If they disagree, be careful.</span></div>',
        unsafe_allow_html=True)

    if res is None:
        st.info("Run a prediction first from **Predict Price**.")
        return

    nn = load_nn()
    if nn is None:
        st.warning("The neural network file `used_car_nn_ensemble.joblib` was not found next to `app.py`.")
        st.markdown("**To enable this page:** run the cell in `nn_training_cell.py` in your Colab notebook "
                    "(it takes a few minutes), download `used_car_nn_ensemble.joblib`, and upload it to GitHub "
                    "in the same folder as `app.py`.")
        return
    if "error" in nn:
        st.error(f"Could not load the neural network file: {nn['error']}")
        st.caption("Make sure the notebook and `requirements.txt` use the same scikit-learn version.")
        return

    models, model, df = nn["models"], bundle["model"], res["df"]
    tree_price = float(res["prediction"])
    P = ensemble_predict(models, df)[:, 0]
    if np.isnan(P).any():
        st.error("The neural networks could not predict this car. Check the inputs.")
        return
    nn_mean, nn_std = float(P.mean()), float(P.std(ddof=1)) if len(P) > 1 else 0.0
    lo, hi = max(0.0, nn_mean - 2 * nn_std), nn_mean + 2 * nn_std
    gap = abs(nn_mean - tree_price) / max(tree_price, 1.0) * 100
    name, _ = model_info()

    c1, c2, c3 = st.columns(3)
    c1.metric(f"{name} price", f"${tree_price:,.0f}")
    c2.metric("Neural network price", f"${nn_mean:,.0f}", f"{nn_mean - tree_price:+,.0f} vs {name}", delta_color="off")
    c3.metric("Difference between models", f"{gap:.1f}%")
    title, text, bgc = _verdict(gap)
    st.markdown(f'<div style="border-radius:14px;padding:12px 18px;margin:10px 0;background:{bgc}">'
                f'<b>{title}</b> · {text}</div>', unsafe_allow_html=True)

    # ---------- chart 1: second opinion
    fig = go.Figure()
    fig.add_trace(go.Bar(x=[hi - lo], y=[""], base=[lo], orientation="h", marker_color="rgba(14,165,233,.30)",
                         name="Neural networks' likely range", hovertemplate=f"${lo:,.0f} – ${hi:,.0f}<extra></extra>"))
    fig.add_trace(go.Scatter(x=P, y=[""] * len(P), mode="markers", name="Each neural network",
                             marker=dict(size=13, color="#38bdf8", line=dict(width=1, color="white")),
                             hovertemplate="$%{x:,.0f}<extra></extra>"))
    fig.add_vline(x=tree_price, line=dict(color="#f59e0b", width=4), annotation_text=name, annotation_position="top")
    fig.add_vline(x=nn_mean, line=dict(color="#0ea5e9", width=3, dash="dash"), annotation_text="Neural avg",
                  annotation_position="bottom")
    pad = max(hi - lo, abs(nn_mean - tree_price), nn_mean * 0.03)
    fig.update_xaxes(tickprefix="$", tickformat=",.0f", range=[min(lo, tree_price) - pad, max(hi, tree_price) + pad])
    fig.update_layout(legend=dict(orientation="h", y=-0.35), barmode="overlay")
    st.plotly_chart(style(fig, dark, "Second opinion", h=260), width="stretch")
    st.caption("Each blue dot is one neural network. The blue band is the range where they agree. "
               "The orange line is your main model.")

    # ---------- chart 2: learned price curves
    st.markdown("#### 📈 How both models see the price change")
    options = [c for c in ("mileage", "year", "horsepower") if c in df.columns]
    pick = st.radio("Change this feature", options, horizontal=True, key="dl_sweep",
                    format_func=lambda c: c.replace("_", " ").title())

    def rng(col):
        s = pd.to_numeric(bg[col], errors="coerce").dropna() if isinstance(bg, pd.DataFrame) and col in bg.columns else pd.Series(dtype=float)
        if col == "mileage":
            return np.linspace(0, 200000, 25)
        if col == "year":
            lo_y = int(s.min()) if len(s) else 2005
            return np.arange(lo_y, max(int(ref_year), lo_y + 1) + 1)
        a, b = (s.quantile([0.02, 0.98]) if len(s) else (100, 400))
        return np.linspace(float(a), float(b), 25)

    xs = rng(pick)
    rep = sweep_frame(df, pick, xs, add_engineered)
    tree_curve = safe_predict(model, rep)
    PN = ensemble_predict(models, rep)
    m, s = PN.mean(axis=0), PN.std(axis=0, ddof=1)

    fig2 = go.Figure()
    fig2.add_trace(go.Scatter(x=xs, y=m + 2 * s, mode="lines", line=dict(width=0), showlegend=False, hoverinfo="skip"))
    fig2.add_trace(go.Scatter(x=xs, y=np.maximum(m - 2 * s, 0), mode="lines", line=dict(width=0), fill="tonexty",
                              fillcolor="rgba(14,165,233,.22)", name="Neural networks' range", hoverinfo="skip"))
    fig2.add_trace(go.Scatter(x=xs, y=m, mode="lines", name="Neural network average", line=dict(color="#0ea5e9", width=3)))
    fig2.add_trace(go.Scatter(x=xs, y=tree_curve, mode="lines", name=name, line=dict(color="#f59e0b", width=3, dash="dot")))
    cur = df[pick].iloc[0]
    if pd.notna(cur):
        fig2.add_trace(go.Scatter(x=[cur], y=[tree_price], mode="markers", name="Your car",
                                  marker=dict(size=14, color="#10b981", line=dict(width=2, color="white"))))
    fig2.update_yaxes(tickprefix="$", tickformat=",.0f")
    fig2.update_xaxes(title=pick.replace("_", " ").title(), tickformat="d" if pick == "year" else ",.0f")
    fig2.update_layout(legend=dict(orientation="h", y=-0.25))
    st.plotly_chart(style(fig2, dark, f"Price vs {pick.replace('_', ' ').title()} (everything else stays the same)", h=420),
                    width="stretch")

    # ---------- honesty table
    st.markdown("#### 🧪 How good is each model? (on cars it never saw)")
    rows = [{"Model": name, "Test MAE ($)": f"{bundle['test_mae']:,.0f}" if bundle.get("test_mae") is not None else "—",
             "Test R²": f"{bundle['test_r2']:.3f}" if bundle.get("test_r2") is not None else "—"},
            {"Model": f"Neural network ensemble ({nn.get('n_nets', len(models))} nets)",
             "Test MAE ($)": f"{nn['test_mae']:,.0f}" if nn.get("test_mae") is not None else "—",
             "Test R²": f"{nn['test_r2']:.3f}" if nn.get("test_r2") is not None else "—"}]
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if nn.get("coverage") is not None:
        st.caption(f"The neural networks' range contained the real price for {nn['coverage']:.0%} of the test cars. "
                   "It is a guide to uncertainty, not a guarantee.")
