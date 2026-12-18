# Laptop Price Prediction — Streamlit

A ready-to-run dashboard for Project 2. The tuned Random Forest and preprocessing were exported from the final notebook. No retraining is needed. Estimates are in the dataset's original units (currency unspecified).

## Run locally
Extract the ZIP. Open a terminal in the extracted folder (Python 3.12 recommended).

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud
1. Create a GitHub repository; upload the extracted files and folders in the repository root, preserving their structure (including .streamlit/config.toml if possible).
2. Sign in at https://share.streamlit.io and connect GitHub.
3. Create an app from an existing repository. Choose your repository, branch main, and main file app.py.
4. Choose Python 3.12 in Advanced settings, then deploy. Use a public repository only if the project team permits sharing the model and derived data.

The app does not need the original CSV or a running training notebook. The included assets are a cleaned specification table, summary and charts taken from the project. The model is intended for academic demonstrations, not live retail pricing.

## Colab demo
Open the separate Colab_Laptop_Price_Demo.ipynb in Google Colab and run its cells. When prompted, upload the original deployment ZIP without extracting it. The notebook displays a live interactive predictor within Colab (not a public Streamlit URL).

## Model details
- Random Forest, selected by training-group CV RMSE
- Held-out R²: 0.8497; RMSE: 15,229.82
- Seven-model comparisons and GridSearchCV results are bundled.
