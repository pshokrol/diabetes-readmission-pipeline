# Diabetes Readmission Prediction Pipeline
## Overview

End-to-end machine learning pipeline to predict 30-day hospital readmission using structured EHR data (Diabetes 130-US Hospitals dataset).

## Dataset

Kaggle: Diabetes 130-US Hospitals Dataset
Download manually and place inside:

data/raw/diabetic_data.csv

## Setup
pip install -r requirements.txt

## Train Model
cd src
python train.py

## Run Inference
python predict.py

## Model

Logistic Regression with preprocessing pipeline:

    - Missing value imputation
    - One-hot encoding
    - Median imputation for numeric features

## Metrics

Typical performance:

    - Accuracy ~ 0.89
    - ROC AUC  ~ 0.65

## Disclaimer

This project is for educational purposes only and not intended for clinical use.