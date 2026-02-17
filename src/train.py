import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score

from clean import load_raw_data, clean_data


DATA_PATH = "data/raw/diabetic_data.csv"
MODEL_PATH = "models/readmission_model.joblib"


def train():

    df = load_raw_data(DATA_PATH)
    df = clean_data(df)

    X = df.drop(columns=["readmitted", "readmit_30d", "encounter_id", "patient_nbr"])
    y = df["readmit_30d"]

    cat_cols = X.select_dtypes(include=["object"]).columns
    num_cols = X.select_dtypes(include=["number"]).columns

    numeric_transformer = Pipeline(
        steps=[("imputer", SimpleImputer(strategy="median"))]
    )

    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, num_cols),
            ("cat", categorical_transformer, cat_cols),
        ]
    )

    clf = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_pred_proba = clf.predict_proba(X_test)[:, 1]

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("ROC AUC:", roc_auc_score(y_test, y_pred_proba))

    joblib.dump(clf, MODEL_PATH)
    print("Model saved to", MODEL_PATH)


if __name__ == "__main__":
    train()
