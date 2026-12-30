import pandas as pd
import joblib

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor

# Load dataset
data = pd.read_csv("data/student_data.csv")

# Remove rows without target
data = data.dropna(subset=["Final_Percentage"])

# Separate input and output
X = data.drop("Final_Percentage", axis=1)
y = pd.to_numeric(data["Final_Percentage"], errors="coerce")

# Keep only valid target rows
valid_rows = y.notna()
X = X.loc[valid_rows].copy()
y = y.loc[valid_rows]

# Identify categorical and numerical columns
categorical_cols = X.select_dtypes(
    include=["object", "category"]
).columns.tolist()

numerical_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

# Convert categorical columns to consistent text
for col in categorical_cols:
    X[col] = X[col].fillna("Unknown").astype(str)

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical_cols),

        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median"))
        ]), numerical_cols)
    ]
)

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=100,
        random_state=42
    ))
])

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "student_model.pkl")

print("Model trained successfully!")
print("Total records:", len(X))
print("Model saved successfully!")