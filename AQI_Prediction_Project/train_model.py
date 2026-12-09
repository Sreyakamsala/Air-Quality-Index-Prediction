import pandas as pd
import joblib
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# Load dataset
data = pd.read_csv("MAIN_PROJECT.csv")

# Drop rows with missing values
data.dropna(inplace=True)

# Define target and features
target_column = "AirQualityIndex"  # Adjust if needed
#X = data.drop(columns=[target_column])
# Drop non-numeric columns (e.g., 'Date')
X = data.drop(columns=[target_column])
X = X.select_dtypes(include=["number"])
y = data[target_column]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train XGBoost model
model = XGBRegressor(n_estimators=200, learning_rate=0.1, max_depth=6, random_state=42)
model.fit(X_train, y_train)

# Save model, scaler, and feature names
joblib.dump(model, "aqi_model.pkl")
joblib.dump(scaler, "scaler.pkl")
joblib.dump(X.columns.tolist(), "feature_names.pkl")

print("✅ Model and scaler saved successfully.")