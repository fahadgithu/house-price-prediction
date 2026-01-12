import json
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score

DATA_PATH = "HousePrice.csv"
MODEL_PATH = "model.pkl"
SCHEMA_PATH = "features.json"
PLOT_PATH = "actual_vs_predicted.png"

FEATURES = ["area", "bedrooms", "bathrooms", "age"]
TARGET = "price"

def format_inr(val):
    try:
        n = int(round(float(val)))
    except:
        return str(val)
    s = str(abs(n))
    if len(s) <= 3:
        res = s
    else:
        res = s[-3:]
        s = s[:-3]
        while len(s) > 0:
            res = s[-2:] + ',' + res
            s = s[:-2]
    if n < 0:
        res = '-' + res
    return '₹' + res

def train():
    print("Loading data from:", DATA_PATH)
    df = pd.read_csv(DATA_PATH).dropna()

    for col in FEATURES + [TARGET]:
        if col not in df.columns:
            raise ValueError(f"Column '{col}' not found in {DATA_PATH}")

    X = df[FEATURES].values
    y = df[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Test MSE: {mse:.2f}")
    print(f"Test R2 : {r2:.4f}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(model, f)
    with open(SCHEMA_PATH, "w") as f:
        json.dump({"features": FEATURES, "target": TARGET}, f, indent=2)

    plt.figure()
    plt.scatter(y_test, y_pred)
    plt.xlabel("Actual Prices")
    plt.ylabel("Predicted Prices")
    plt.title("Actual vs Predicted House Prices")
    plt.savefig(PLOT_PATH, bbox_inches="tight")
    print(f"Saved model -> {MODEL_PATH}")
    print(f"Saved schema -> {SCHEMA_PATH}")
    print(f"Saved plot   -> {PLOT_PATH}")

def predict_interactive():
    with open(SCHEMA_PATH, "r") as f:
        schema = json.load(f)
    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    print("\nEnter house details (press Enter to use example in brackets):")
    def ask(name, example, cast=float):
        s = input(f"{name} [{example}]: ").strip()
        if s == "":
            return cast(example)
        return cast(s)

    area = ask("Area (sq ft)", 2500, float)
    bedrooms = ask("Bedrooms", 3, int)
    bathrooms = ask("Bathrooms", 2, int)
    age = ask("Age (years)", 5, int)

    new_house = np.array([[area, bedrooms, bathrooms, age]])
    pred = model.predict(new_house)[0]
    print("\nPredicted Price:", format_inr(pred))

def predict_from_csv(path):
    with open(SCHEMA_PATH, "r") as f:
        schema = json.load(f)
    feature_cols = schema["features"]

    with open(MODEL_PATH, "rb") as f:
        model = pickle.load(f)

    df = pd.read_csv(path)
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    preds = model.predict(df[feature_cols].values)
    out = df.copy()
    out["predicted_price"] = preds
    out["predicted_price_inr"] = [format_inr(p) for p in preds]

    out_path = path.replace(".csv", "_with_predictions.csv")
    out.to_csv(out_path, index=False)
    print("Saved predictions ->", out_path)

def main():
    print("""
============================
House Price App (Beginner)
============================
1) Train model from HousePrice.csv
2) Predict price (interactive)
3) Predict prices from CSV file
4) Exit
""")
    while True:
        choice = input("Choose an option (1/2/3/4): ").strip()
        if choice == "1":
            train()
        elif choice == "2":
            try:
                predict_interactive()
            except FileNotFoundError:
                print("Model not found. Please run option 1 (Train) first.")
        elif choice == "3":
            path = input("Enter input CSV path: ").strip()
            try:
                predict_from_csv(path)
            except FileNotFoundError:
                print("File not found. Please check the path and try again.")
            except ValueError as e:
                print("Error:", e)
            except Exception as e:
                print("Unexpected error:", e)
        elif choice == "4":
            print("Goodbye!")
            break
        else:
            print("Invalid choice. Please enter 1, 2, 3, or 4.")

if __name__ == "__main__":
    main()
