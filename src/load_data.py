from pathlib import Path

import pandas as pd

REQUIRED_COLUMNS = [
    "Person_ID",
    "Age",
    "Gender",
    "Occupation",
    "Daily_Screen_Time",
    "Social_Media_Usage",
    "Night_Usage",
    "Sleep_Hours",
    "Stress_Level",
    "Work_Study_Hours",
    "Physical_Activity",
    "Social_Interaction_Score",
    "Caffeine_Intake",
    "Smoking",
    "Alcohol",
    "Depression",
    "Anxiety",
    "Burnout",
]


def load_mental_health_data(path: Path | str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = set(REQUIRED_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns: {sorted(missing)}")
    return df


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing_pct": (df.isna().mean() * 100).round(2),
            "unique_values": df.nunique(),
        }
    )
    return report.sort_index()
