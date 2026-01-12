import streamlit as st
import numpy as np
import pandas as pd
import pickle, json, os
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

# Paths
DATA_PATH = "HousePrice.csv"
MODEL_PATH = "model.pkl"
SCHEMA_PATH = "features.json"
FEATURES = ["area", "bedrooms", "bathrooms", "age"]
TARGET = "price"

def format_inr(val):
    n = int(round(float(val)))
    s = str(abs(n))
    if len(s) <= 3:
        res = s
    else:
        res = s[-3:]
        s = s[:-3]
        while len(s) > 0:
            res = s[-2:] + "," + res
            s = s[:-2]
    if n < 0:
        res = "-" + res
    return "₹" + res

# Function to train model
def train_model():
    df = pd.read_csv(DATA_PATH).dropna()
    X = df[FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCHEMA_PATH, "w") as f:
        json.dump({"features": FEATURES, "target": TARGET}, f, indent=2)
    return mse, r2

# Function to load model
def load_model():
    with open(MODEL_PATH, "rb") as f:
        return pickle.load(f)

# ---------------- UI -----------------
st.set_page_config(page_title="House Price Prediction", layout="centered")
st.title("🏠 House Price Prediction App")
st.write("Predict house prices based on area, bedrooms, bathrooms, and age.")

menu = st.sidebar.selectbox("Menu", ["Train Model", "Predict One House", "Predict from CSV"])

if menu == "Train Model":
    st.subheader("🔧 Train the Model")
    if st.button("Train Now"):
        mse, r2 = train_model()
        st.success(f"Model trained successfully!\n\nMSE: {mse:.2f}\nR²: {r2:.4f}")

elif menu == "Predict One House":
    st.subheader("🏡 Predict for a Single House")

    # Inputs
    area = st.number_input("Area (sq ft)", value=2500)
    bedrooms = st.number_input("Bedrooms", value=3)
    bathrooms = st.number_input("Bathrooms", value=2)
    age = st.number_input("Age (years)", value=5)

    if st.button("Predict Price"):
        if not os.path.exists(MODEL_PATH):
            st.error("⚠️ Model not found. Please train it first.")
        else:
            model = load_model()
            new_house = np.array([[area, bedrooms, bathrooms, age]])
            pred = model.predict(new_house)[0]
            st.success(f"Predicted Price: {format_inr(pred)}")

elif menu == "Predict from CSV":
    st.subheader("📂 Predict Prices from a CSV File")
    uploaded = st.file_uploader("Upload your CSV file", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
        st.write("Uploaded Data:")
        st.dataframe(df.head())

        if st.button("Predict for all"):
            if not os.path.exists(MODEL_PATH):
                st.error("⚠️ Model not found. Please train it first.")
            else:
                model = load_model()
                preds = model.predict(df[FEATURES])
                df["Predicted Price"] = [format_inr(p) for p in preds]
                st.success("✅ Predictions complete!")
                st.dataframe(df)
                csv = df.to_csv(index=False).encode("utf-8")
                st.download_button("Download Predictions CSV", csv, "predicted_prices.csv", "text/csv")
