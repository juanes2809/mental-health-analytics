from pathlib import Path

from src.analysis import (
    correlation_matrix,
    occupation_summary,
    save_correlation_heatmap,
    save_sleep_violin,
    train_burnout_model,
)
from src.features import add_burnout_risk_flag, encode_categoricals
from src.load_data import data_quality_report, load_mental_health_data

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "mental_health.csv"
OUTPUT_DIR = ROOT / "output"


def main() -> None:
    OUTPUT_DIR.mkdir(exist_ok=True)

    df = load_mental_health_data(DATA_PATH)
    df = add_burnout_risk_flag(df)
    df = encode_categoricals(df)

    quality = data_quality_report(df)
    summary = occupation_summary(df)
    corr = correlation_matrix(df)
    model_results = train_burnout_model(df)

    quality.to_csv(OUTPUT_DIR / "data_quality_report.csv")
    summary.to_csv(OUTPUT_DIR / "occupation_summary.csv", index=False)
    corr.to_csv(OUTPUT_DIR / "correlation_matrix.csv")

    save_sleep_violin(df, OUTPUT_DIR / "sleep_by_occupation.png")
    save_correlation_heatmap(corr, OUTPUT_DIR / "correlation_heatmap.png")

    print("=== Mental Health Analytics ===")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    print(f"High burnout risk share: {(df['burnout_risk'] == 'high_risk').mean():.1%}")
    print("\nTop segments by burnout rate:")
    print(summary.head(3).to_string(index=False))
    print(f"\nLogistic regression ROC-AUC: {model_results['roc_auc']:.3f}")
    print(model_results["report"])
    print(f"\nArtifacts saved to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
