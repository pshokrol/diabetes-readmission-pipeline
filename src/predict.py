import joblib
import pandas as pd

MODEL_PATH = "models/readmission_model.joblib"


def predict(patient_dict: dict):

    model = joblib.load(MODEL_PATH)

    df = pd.DataFrame([patient_dict])

    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0, 1]

    return {
        "prediction": int(prediction),
        "probability": float(probability),
    }


if __name__ == "__main__":

    example_patient = {
        "race": "Caucasian",
        "gender": "Female",
        "age": "[70-80)",
        "weight": None,
        "admission_type_id": 1,
        "discharge_disposition_id": 1,
        "admission_source_id": 7,
        "time_in_hospital": 3,
        "payer_code": None,
        "medical_specialty": None,
        "num_lab_procedures": 40,
        "num_procedures": 1,
        "num_medications": 10,
        "number_outpatient": 0,
        "number_emergency": 0,
        "number_inpatient": 0,
        "diag_1": "250.83",
        "diag_2": None,
        "diag_3": None,
        "number_diagnoses": 5,
        "max_glu_serum": "None",
        "A1Cresult": "None",
        "metformin": "No",
        "repaglinide": "No",
        "nateglinide": "No",
        "chlorpropamide": "No",
        "glimepiride": "No",
        "acetohexamide": "No",
        "glipizide": "No",
        "glyburide": "No",
        "tolbutamide": "No",
        "pioglitazone": "No",
        "rosiglitazone": "No",
        "acarbose": "No",
        "miglitol": "No",
        "troglitazone": "No",
        "tolazamide": "No",
        "examide": "No",
        "citoglipton": "No",
        "insulin": "No",
        "glyburide-metformin": "No",
        "glipizide-metformin": "No",
        "glimepiride-pioglitazone": "No",
        "metformin-rosiglitazone": "No",
        "metformin-pioglitazone": "No",
        "change": "No",
        "diabetesMed": "No",
    }
    result = predict(example_patient)
    print(result)
