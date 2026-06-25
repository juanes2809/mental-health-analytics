import numpy as np
import pandas as pd

GENDER_MAP = {"Female": 1, "Male": 0, "Other": 2}
ACTIVITY_MAP = {"Low": 0, "Medium": 1, "High": 2}


def add_burnout_risk_flag(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["burnout_risk"] = np.where(
        (out["Stress_Level"] > 7) & (out["Sleep_Hours"] < 6),
        "high_risk",
        "stable",
    )
    return out


def encode_categoricals(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    out["gender_encoded"] = out["Gender"].map(GENDER_MAP)
    out["activity_encoded"] = out["Physical_Activity"].map(ACTIVITY_MAP)
    return out


def build_model_matrix(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    feature_cols = [
        "Age",
        "Daily_Screen_Time",
        "Social_Media_Usage",
        "Night_Usage",
        "Sleep_Hours",
        "Stress_Level",
        "Work_Study_Hours",
        "Social_Interaction_Score",
        "Caffeine_Intake",
        "Smoking",
        "Alcohol",
        "Depression",
        "Anxiety",
        "gender_encoded",
        "activity_encoded",
    ]
    X = df[feature_cols].copy()
    y = df["Burnout"].astype(int)
    return X, y
