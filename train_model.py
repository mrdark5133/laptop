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

    # Load Dataset
    df = pd.read_csv(csv_path)
    df.columns = df.columns.str.strip()

    # --------------------------
    # Missing Values
    # --------------------------
    from pandas.api.types import is_numeric_dtype

    for col in df.columns:

        if is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode().iloc[0])
    # --------------------------
    # Clean Price
    # --------------------------
    df["Price"] = (
        df["Price"]
        .astype(str)
        .str.replace(r"[^\d.]", "", regex=True)
    )

    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df = df.dropna()

    # --------------------------
    # Encode Categorical Columns
    # --------------------------
    encoders = {}

    categorical_cols = df.select_dtypes(include="object").columns.tolist()

    if "Price" in categorical_cols:
        categorical_cols.remove("Price")

    for col in categorical_cols:
        le = LabelEncoder()

        df[col] = le.fit_transform(df[col].astype(str))

        encoders[col] = le

    # --------------------------
    # Features and Target
    # --------------------------
    X = df.drop("Price", axis=1)

    y = df["Price"]

    feature_names = X.columns.tolist()

    # --------------------------
    # Scaling
    # --------------------------
    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    # --------------------------
    # Train Test Split
    # --------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42
    )

    # --------------------------
    # Train Model
    # --------------------------
    model = GradientBoostingRegressor(
        random_state=42
    )

    model.fit(X_train, y_train)

    # --------------------------
    # Evaluation
    # --------------------------
    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)

    mae = mean_absolute_error(y_test, y_pred)

    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    print("="*50)
    print("MODEL TRAINED SUCCESSFULLY")
    print("="*50)
    print(f"R² Score : {r2:.4f}")
    print(f"MAE      : {mae:.2f}")
    print(f"RMSE     : {rmse:.2f}")
    print("="*50)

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

    print("\nDataset Shape:", dataset.shape)
    print("Number of Features:", len(feature_names))
    print("Training Completed.")