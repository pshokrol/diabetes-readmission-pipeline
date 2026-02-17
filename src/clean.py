import pandas as pd
import numpy as np


MISSING_TOKENS = ["?", "Unknown/Invalid", ""]


def load_raw_data(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Replace missing tokens
    df = df.replace(MISSING_TOKENS, np.nan)

    # Drop duplicates
    df = df.drop_duplicates()

    # Create binary target
    df["readmit_30d"] = (df["readmitted"] == "<30").astype(int)

    return df
