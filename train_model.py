import os
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import (
    r2_score,
    mean_absolute_error,
    mean_squared_error
)

# -------------------------------------------------------
# Train Model Function
# -------------------------------------------------------
def train_model(csv_path="master_laptop_dataset.csv"):

    # ---------------------------------------------------
    # Locate dataset file
    # ---------------------------------------------------
    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, csv_path)

    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found:\n{csv_path}\n\n"
            "Make sure master_laptop_dataset.csv is in the project folder."
        )

    # ---------------------------------------------------
    # Load Dataset
    # ---------------------------------------------------
    df = pd.read_csv(csv_path)

    # Remove extra spaces from column names
    df.columns = df.columns.str.strip()

    # ---------------------------------------------------
    # Fill Missing Values
    # ---------------------------------------------------
    from pandas.api.types import is_numeric_dtype

    for col in df.columns:

        if is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

    # ---------------------------------------------------
    # Clean Price Column
    # ---------------------------------------------------
    df["Price"] = (
        df["Price"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
    )

    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")

    df = df.dropna()

    # ---------------------------------------------------
    # Encode Categorical Columns
    # ---------------------------------------------------
    encoders = {}

    categorical_cols = df.select_dtypes(include=["object"]).columns.tolist()

    if "Price" in categorical_cols:
        categorical_cols.remove("Price")

    for col in categorical_cols:

        encoder = LabelEncoder()

        df[col] = encoder.fit_transform(df[col].astype(str))

        encoders[col] = encoder

    # ---------------------------------------------------
    # Features & Target
    # ---------------------------------------------------
    X = df.drop("Price", axis=1)

    y = df["Price"]

    feature_names = X.columns.tolist()

    # ---------------------------------------------------
    # Scaling
    # ---------------------------------------------------
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # ---------------------------------------------------
    # Train Test Split
    # ---------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.20,
        random_state=42
    )

    # ---------------------------------------------------
    # Train Model
    # ---------------------------------------------------
    model = GradientBoostingRegressor(
        random_state=42
    )

    model.fit(X_train, y_train)

    # ---------------------------------------------------
    # Evaluate Model
    # ---------------------------------------------------
    predictions = model.predict(X_test)

    r2 = r2_score(y_test, predictions)

    mae = mean_absolute_error(y_test, predictions)

    rmse = np.sqrt(mean_squared_error(y_test, predictions))

    # ---------------------------------------------------
    # Print Results
    # ---------------------------------------------------
    print("=" * 60)
    print("MODEL TRAINED SUCCESSFULLY")
    print("=" * 60)
    print(f"Dataset Shape : {df.shape}")
    print(f"Features      : {len(feature_names)}")
    print(f"R² Score      : {r2:.4f}")
    print(f"MAE           : {mae:.2f}")
    print(f"RMSE          : {rmse:.2f}")
    print("=" * 60)

    # ---------------------------------------------------
    # Return Objects
    # ---------------------------------------------------
    return (
        model,
        scaler,
        encoders,
        feature_names,
        df,
        r2
    )


# -------------------------------------------------------
# Run Standalone
# -------------------------------------------------------
if __name__ == "__main__":

    (
        model,
        scaler,
        encoders,
        feature_names,
        dataset,
        accuracy
    ) = train_model()

    print("\nTraining Completed Successfully.")
    print(f"Dataset Shape : {dataset.shape}")
    print(f"Number of Features : {len(feature_names)}")
    print(f"Model Accuracy (R²): {accuracy:.4f}")
