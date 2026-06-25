from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.features import encode_categoricals, build_model_matrix


def occupation_summary(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby("Occupation", as_index=False)
        .agg(
            users=("Person_ID", "count"),
            avg_screen_time=("Daily_Screen_Time", "mean"),
            avg_sleep_hours=("Sleep_Hours", "mean"),
            avg_stress=("Stress_Level", "mean"),
            burnout_rate=("Burnout", "mean"),
            high_risk_share=("burnout_risk", lambda s: (s == "high_risk").mean()),
        )
        .assign(
            burnout_rate=lambda d: (d["burnout_rate"] * 100).round(1),
            high_risk_share=lambda d: (d["high_risk_share"] * 100).round(1),
            avg_screen_time=lambda d: d["avg_screen_time"].round(2),
            avg_sleep_hours=lambda d: d["avg_sleep_hours"].round(2),
            avg_stress=lambda d: d["avg_stress"].round(2),
        )
        .sort_values("burnout_rate", ascending=False)
    )


def correlation_matrix(df: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "Daily_Screen_Time",
        "Sleep_Hours",
        "Stress_Level",
        "Depression",
        "Anxiety",
        "Burnout",
    ]
    return df[cols].corr(method="pearson")


def train_burnout_model(df: pd.DataFrame, random_state: int = 42) -> dict:
    encoded = encode_categoricals(df)
    X, y = build_model_matrix(encoded)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=random_state, stratify=y
    )

    model = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
        ]
    )
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)

    return {
        "model": model,
        "roc_auc": roc_auc_score(y_test, y_prob),
        "report": classification_report(y_test, y_pred, digits=3),
        "test_size": len(y_test),
    }


def save_sleep_violin(df: pd.DataFrame, output_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    sns.violinplot(data=df, x="Occupation", y="Sleep_Hours", hue="Occupation", legend=False)
    plt.title("Sleep Hours Distribution by Occupation")
    plt.xlabel("Occupation")
    plt.ylabel("Sleep Hours")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()


def save_correlation_heatmap(corr: pd.DataFrame, output_path: Path) -> None:
    mask = corr.isna() | (corr == 1.0)
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        cmap="coolwarm",
        fmt=".2f",
        linewidths=0.5,
        vmin=-1,
        vmax=1,
    )
    plt.title("Behavioral Health Correlation Matrix")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close()
