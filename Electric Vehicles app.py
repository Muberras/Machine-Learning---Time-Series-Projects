import streamlit as st
import pandas as pd
import json, joblib, os
from statsmodels.tsa.statespace.sarimax import SARIMAXResults

st.set_page_config(page_title="Electric Vehicles — Time Series Forecast", page_icon="🔋", layout="centered")
st.title("Electric Vehicles — Time Series Forecast")

def load_meta(path="ev_ts_meta.json"):
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}

def load_model(meta):
    mf = meta.get("model_file", "ev_ts_model.pkl")
    if mf.endswith(".pkl") and os.path.exists(mf):
        try:
            return SARIMAXResults.load(mf)
        except Exception:
            pass
    if os.path.exists(mf):
        return joblib.load(mf)
    if os.path.exists("ev_ts_model.pkl"):
        try:
            return SARIMAXResults.load("ev_ts_model.pkl")
        except Exception:
            pass
    if os.path.exists("ev_ts_model.joblib"):
        return joblib.load("ev_ts_model.joblib")
    return None

meta = load_meta()
model = load_model(meta)

steps = st.number_input("Forecast steps", min_value=1, value=24, step=1)

if st.button("Forecast"):
    if model is None:
        st.error("Model not found.")
    else:
        try:
            if hasattr(model, "get_forecast"):
                pred = model.get_forecast(steps=int(steps))
                mean = pred.predicted_mean
                ci = pred.conf_int()
                out = pd.DataFrame({"forecast": mean})
                if ci is not None and ci.shape[1] >= 2:
                    out["lower"] = ci.iloc[:,0]
                    out["upper"] = ci.iloc[:,1]
            else:
                yhat = model.predict(n_periods=int(steps)) if hasattr(model, "predict") else None
                if yhat is None:
                    raise RuntimeError("Unsupported model type.")
                out = pd.DataFrame({"forecast": pd.Series(yhat)})
            st.line_chart(out)
            st.dataframe(out, use_container_width=True)
        except Exception as e:
            st.error(str(e))
