from pathlib import Path
import sys
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_FILENAME = "used_car_nn_ensemble.joblib"


def _log1p(y):
    y_arr = np.clip(np.asarray(y, dtype=float), 0.0, None)
    return np.log1p(y_arr)


def _expm1_clipped(y):
    y_arr = np.clip(np.asarray(y, dtype=float), 0.0, 20.0)
    return np.expm1(y_arr)


def _install_pickle_shims():
    for name in ("main", "__main__", "app", __name__):
        mod = sys.modules.get(name)
        if mod is not None:
            setattr(mod, "_log1p", _log1p)
            setattr(mod, "_expm1_clipped", _expm1_clipped)


_install_pickle_shims()


def _align_df_for_estimator(estimator, df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()

    cols = None
    regressor = getattr(estimator, "regressor_", None)
    preprocessor = (
        regressor.named_steps.get("preprocessor")
        if regressor is not None and hasattr(regressor, "named_steps")
        else None
    )

    for est in (estimator, regressor, preprocessor):
        if est is not None and hasattr(est, "feature_names_in_"):
            cols = list(est.feature_names_in_)
            break

    if cols is not None:
        for col in cols:
            if col not in out.columns:
                out[col] = np.nan
        out = out[cols]

    for col in out.select_dtypes(include=["object", "string"]).columns:
        out[col] = out[col].where(out[col].isna(), out[col].astype(str))

    return out


def ensemble_predict(models, df: pd.DataFrame) -> np.ndarray:
    if not isinstance(models, (list, tuple)):
        models = [models]

    preds = []
    for m in models:
        aligned = _align_df_for_estimator(m, df)
        pred = np.asarray(m.predict(aligned), dtype=float).reshape(-1)
        preds.append(pred)

    stacked = np.vstack(preds)
    mean_pred = stacked.mean(axis=0)
    std_pred = (
        stacked.std(axis=0, ddof=1)
        if stacked.shape[0] > 1
        else np.zeros(stacked.shape[1], dtype=float)
    )
    return np.column_stack([mean_pred, std_pred])


@st.cache_resource
def _load_nn_bundle(model_path: str):
    _install_pickle_shims()
    return joblib.load(model_path)


def _resolve_model_path() -> Path | None:
    app_dir = Path(__file__).resolve().parent
    for p in (app_dir / MODEL_FILENAME, Path.cwd() / MODEL_FILENAME):
        if p.exists():
            return p
    return None


def render(
    res=None,
    bundle=None,
    bg=None,
    dark=None,
    style=None,
    add_engineered=None,
    safe_predict=None,
    model_info=None,
    REFERENCE_YEAR=None,
):
    _install_pickle_shims()
    st.subheader("Deep Learning Lab")
    st.caption(
        "Classical ML models usually generalize faster and more reliably on tabular car data, "
        "while this neural ensemble adds non-linear capacity and inter-network uncertainty (±2 std)."
    )

    model_path = _resolve_model_path()
    if model_path is None:
        st.warning(
            f"Could not find `{MODEL_FILENAME}` next to `app.py`. "
            "Move the file into the project folder and reload."
        )
        return

    try:
        nn_bundle = _load_nn_bundle(str(model_path))
    except Exception as exc:
        st.error(f"Failed to load `{MODEL_FILENAME}`: {exc}")
        return

    models = nn_bundle.get("models") if isinstance(nn_bundle, dict) else nn_bundle
    if not models:
        st.error("The ensemble bundle does not contain valid models.")
        return

    if isinstance(nn_bundle, dict):
        c1, c2, c3 = st.columns(3)
        if "test_mae" in nn_bundle:
            c1.metric("Test MAE", f"{nn_bundle['test_mae']:,.0f}")
        if "test_r2" in nn_bundle:
            c2.metric("Test R2", f"{nn_bundle['test_r2']:.4f}")
        if "coverage" in nn_bundle:
            c3.metric("Coverage (±2 std)", f"{nn_bundle['coverage']:.0%}")

    source_df = None
    if isinstance(res, dict):
        for key in ("X_test_display", "X_test", "df_sample", "sample_df", "data"):
            val = res.get(key)
            if isinstance(val, pd.DataFrame) and not val.empty:
                source_df = val
                break

    if source_df is None:
        st.info(
            "Ensemble loaded. Upload a CSV file to run batch predictions "
            "or connect an evaluation table from `app.py`."
        )
        uploaded = st.file_uploader("Upload CSV for prediction", type=["csv"], key="dl_lab_csv")
        if uploaded is None:
            return
        source_df = pd.read_csv(uploaded, low_memory=False)

    df = source_df.copy()
    if callable(add_engineered):
        try:
            df = add_engineered(df)
        except Exception:
            pass

    pred_matrix = ensemble_predict(models, df)
    out_df = df.copy()
    out_df["nn_ensemble_pred"] = pred_matrix[:, 0]
    out_df["nn_ensemble_std"] = pred_matrix[:, 1]

    st.dataframe(out_df.head(50), use_container_width=True)

    csv_bytes = out_df.to_csv(index=False).encode("utf-8")
    st.download_button(
        label="Download full predictions (CSV)",
        data=csv_bytes,
        file_name="predictions_nn_ensemble.csv",
        mime="text/csv",
        key="dl_lab_download_csv",
    )
