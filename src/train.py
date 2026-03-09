# train.py
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load your data
data = pd.read_csv("data/your_data.csv")

# Define target
target = "final_result"

# Features
numeric_cols = ["attendance_percentage", "study_hours_per_week", "previous_grade"]
categorical_cols = ["parent_education", "internet_access", "extra_classes"]

X = data[numeric_cols + categorical_cols]
y = data[target]

# Preprocessing
preprocessor = ColumnTransformer(
    transformers=[
        ("num", StandardScaler(), numeric_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols),
    ]
)

# Pipeline
pipeline = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", RandomForestClassifier(n_estimators=100, random_state=42))
])

# Split data
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train
pipeline.fit(X_train, y_train)

# Save pipeline and metadata
joblib.dump(pipeline, "models/pipeline.joblib")
joblib.dump({"numeric_cols": numeric_cols, "categorical_cols": categorical_cols}, "models/metadata.json")

print("Training complete! Model saved to models/pipeline.joblib")
