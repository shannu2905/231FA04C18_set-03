
import pandas as pd
import joblib
import os

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score


def train_model(data_path):

    df = pd.read_csv(data_path)
    df = df.drop_duplicates()

    X = df.drop("congestion_level", axis=1)
    y = df["congestion_level"].astype(str).str.strip().str.lower()

    categorical = X.select_dtypes(include=["object"]).columns.tolist()
    numerical = X.select_dtypes(include=["number"]).columns.tolist()

    preprocessor = ColumnTransformer([
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ]), numerical),

        ("cat", Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]), categorical)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    model = Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", RandomForestClassifier(
            n_estimators=100,
            random_state=42
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    f1 = f1_score(y_test, predictions, average="macro")

    os.makedirs("models", exist_ok=True)
    joblib.dump(model, "models/ci_model.joblib")

    print("Accuracy:", accuracy)
    print("Macro F1:", f1)
    print("Model saved successfully!")

    return accuracy, f1


if __name__ == "__main__":

    train_model("data/set3_traffic_congestion.csv")
