from pathlib import Path
import json

import joblib
import pandas as pd
import streamlit as st

from laptop_price_artifacts.preprocessing import prepare_laptop_features

ROOT = Path(__file__).resolve().parent
ARTIFACTS = ROOT / "laptop_price_artifacts"
ASSETS = ROOT / "assets"

st.set_page_config(page_title="Laptop Price Prediction", page_icon="💻", layout="wide")


@st.cache_resource
def load_model():
    # Load only the model distributed with this project.
    return joblib.load(ARTIFACTS / "model.pkl")


@st.cache_data
def load_project_data():
    return (
        pd.read_csv(ASSETS / "specifications.csv"),
        json.loads((ASSETS / "summary.json").read_text()),
        json.loads((ARTIFACTS / "metadata.json").read_text()),
        pd.read_csv(ARTIFACTS / "model_comparison.csv"),
        pd.read_csv(ARTIFACTS / "tuning_comparison.csv"),
        pd.read_csv(ARTIFACTS / "cv_comparison.csv"),
    )


specs, summary, metadata, comparison, tuning, cv = load_project_data()
model = load_model()


def options(column):
    return sorted(specs[column].dropna().unique().tolist())


def choice(label, column, default):
    values = options(column)
    return st.selectbox(label, values, index=values.index(default) if default in values else 0)


st.title("💻 Laptop Price Prediction")
st.caption("Machine Learning · Regression project")

predictor, insights, performance = st.tabs(["Live Price Predictor", "Data Insights", "Model Performance"])

with predictor:
    st.subheader("Configure your laptop")
    st.write("Select the specifications to estimate its price.")
    with st.form("laptop_form"):
        left, right = st.columns(2, gap="large")
        with left:
            brand = choice("Brand", "Company", "HP")
            laptop_type = choice("Laptop type", "TypeName", "Notebook")
            cpu = choice("CPU", "Cpu", "Intel Core i5 7200U 2.5GHz")
            ram = st.selectbox("RAM (GB)", options("Ram"), index=options("Ram").index(8))
            storage = choice("Storage", "Memory", "256GB SSD")
        with right:
            gpu = choice("GPU", "Gpu", "Intel HD Graphics 620")
            os_name = choice("Operating system", "OpSys", "Windows 10")
            inches = st.slider("Screen size (inches)", float(specs.Inches.min()), float(specs.Inches.max()), 15.6, 0.1)
            weight = st.slider("Weight (kg)", float(specs.Weight.min()), float(specs.Weight.max()), 1.86, 0.01)
            resolution = choice("Screen resolution / panel", "ScreenResolution", "Full HD 1920x1080")
        submit = st.form_submit_button("Predict Laptop Price", type="primary", width="stretch")

    if submit:
        raw = pd.DataFrame([{
            "Company": brand, "TypeName": laptop_type, "Cpu": cpu,
            "Ram": f"{ram}GB", "Memory": storage, "Gpu": gpu,
            "OpSys": os_name, "Inches": inches, "Weight": f"{weight}kg",
            "ScreenResolution": resolution
        }])
        try:
            engineered = prepare_laptop_features(raw)
            price = float(model.predict(engineered)[0])
            st.session_state["prediction"] = price
            st.session_state["configuration"] = f"{brand} · {laptop_type} · {ram} GB RAM · {storage}"
        except (ValueError, TypeError, KeyError) as error:
            st.session_state.pop("prediction", None)
            st.error(f"Please review the specifications: {error}")
    if "prediction" in st.session_state:
        with st.container(border=True):
            st.caption(st.session_state["configuration"])
            st.metric("Estimated price", f'{st.session_state["prediction"]:,.2f}')
            st.caption("Original dataset units (currency unspecified).")
    st.info("This is an educational estimate from historical laptop records. It is not a current retail quotation. Unusual combinations may be less reliable.")

with insights:
    st.subheader("Dataset at a glance")
    a, b, c, d = st.columns(4)
    a.metric("Original records", f'{summary["original_rows"]:,}')
    b.metric("Cleaned records", f'{summary["clean_rows"]:,}')
    c.metric("Predictors", summary["features"])
    d.metric("Brands", summary["brands"])
    st.caption(f'Median price: {summary["median_price"]:,.2f} • Prices in original dataset units.')
    st.subheader("Price patterns")
    col1, col2 = st.columns(2)
    with col1:
        st.image(str(ASSETS / "price_distribution.png"), width="stretch")
        st.caption("Prices are right-skewed; premium devices form a smaller upper tail.")
        st.image(str(ASSETS / "type_price.png"), width="stretch")
        st.caption("Workstations have the highest median price in the cleaned data.")
    with col2:
        st.image(str(ASSETS / "ram_price.png"), width="stretch")
        st.caption("Median price generally rises with RAM, but other specs also matter.")
        st.image(str(ASSETS / "correlation.png"), width="stretch")
        st.caption("RAM and SSD capacity are positively associated with price.")
    st.subheader("Example input records")
    st.dataframe(specs.head(20), hide_index=True, width="stretch")

with performance:
    st.subheader("Selected model")
    metrics = metadata["test_metrics"]
    a, b, c, d = st.columns(4)
    a.metric("Model", metadata["selected_model"])
    b.metric("Test R²", f'{metrics["R2"]:.4f}')
    c.metric("Test RMSE", f'{metrics["RMSE"]:,.2f}')
    d.metric("Test MAE", f'{metrics["MAE"]:,.2f}')
    st.caption(f'Training: {metadata["train_rows"]} records · Test: {metadata["test_rows"]} records · 5-fold grouped cross-validation')
    st.subheader("Seven-model comparison — held-out test set")
    st.dataframe(comparison.style.format({"MAE":"{:,.2f}", "MSE":"{:,.2f}", "RMSE":"{:,.2f}", "R2":"{:.4f}"}),
                 hide_index=True, width="stretch")
    st.caption(f'{metadata["baseline_test_leader"]} leads the test baseline table. {metadata["selected_model"]} was selected using training CV RMSE, not the test set.')
    with st.expander("Training cross-validation results"):
        st.dataframe(cv.style.format(precision=4), hide_index=True, width="stretch")
    st.subheader("GridSearchCV — before vs. after")
    st.dataframe(tuning.style.format({"CV_RMSE":"{:,.2f}", "MAE":"{:,.2f}", "MSE":"{:,.2f}", "RMSE":"{:,.2f}", "R2":"{:.4f}"}),
                 hide_index=True, width="stretch")
    with st.expander("Best parameters"):
        st.json({k.split("__")[-1]: v for k, v in metadata["best_params"].items()})
    st.subheader("Feature importance")
    st.image(str(ASSETS / "feature_importance.png"), width=850)
    st.caption("Permutation importance measures the increase in test RMSE after shuffling each feature. It is not a causal relationship.")
