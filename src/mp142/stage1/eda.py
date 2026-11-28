
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parents[3]

DATA_CANDIDATES = [
    ROOT / "data" / "raw" / "train.csv",
    ROOT / "data" / "train.csv",
]

REPORT_DIR = ROOT / "reports" / "eda"
PLOT_DIR = REPORT_DIR / "plots"


def load_train_data():
    for path in DATA_CANDIDATES:
        if path.exists():
            print(f"Loading dataset: {path}")
            return pd.read_csv(path)

    raise FileNotFoundError(
        "train.csv not found. Checked:\n"
        + "\n".join(str(p) for p in DATA_CANDIDATES)
    )


def basic_overview(df):
    print("\n" + "=" * 60)
    print("1. DATASET OVERVIEW")
    print("=" * 60)

    print(f"Rows: {df.shape[0]}")
    print(f"Columns: {df.shape[1]}")

    print("\nColumn Names:")
    print(df.columns.tolist())

    print("\nData Types:")
    print(df.dtypes)

    print("\nMissing Values:")
    print(df.isnull().sum())

    print("\nNumerical Summary:")
    print(df.describe().round(2))


def categorical_analysis(df):
    print("\n" + "=" * 60)
    print("2. CATEGORICAL ANALYSIS")
    print("=" * 60)

    for col in ["crop", "chamber"]:
        if col in df.columns:
            print(f"\nValue counts for {col}:")
            print(df[col].value_counts(dropna=False))


def spoilage_analysis(df):
    print("\n" + "=" * 60)
    print("3. TARGET ANALYSIS: SPOILAGE_PCT")
    print("=" * 60)

    target = "spoilage_pct"

    if target not in df.columns:
        print("Target column not found.")
        return

    print("\nTarget Statistics:")
    print(df[target].describe().round(2))

    print("\nSpoilage by Crop:")
    if "crop" in df.columns:
        print(
            df.groupby("crop", dropna=False)[target]
            .agg(["count", "mean", "median", "min", "max"])
            .round(2)
        )

    print("\nSpoilage by Chamber:")
    if "chamber" in df.columns:
        print(
            df.groupby("chamber", dropna=False)[target]
            .agg(["count", "mean", "median", "min", "max"])
            .round(2)
        )

    if {"crop", "chamber"}.issubset(df.columns):
        print("\nSpoilage by Crop and Chamber:")
        print(
            df.pivot_table(
                index="crop",
                columns="chamber",
                values=target,
                aggfunc="mean"
            ).round(2)
        )


def correlation_analysis(df):
    print("\n" + "=" * 60)
    print("4. CORRELATION ANALYSIS")
    print("=" * 60)

    numeric_df = df.select_dtypes(include="number")

    correlation = numeric_df.corr()

    print("\nCorrelation Matrix:")
    print(correlation.round(2))

    if "spoilage_pct" in correlation.columns:
        print("\nCorrelation with Spoilage:")
        print(
            correlation["spoilage_pct"]
            .sort_values(ascending=False)
            .round(3)
        )

    correlation.to_csv(REPORT_DIR / "correlation_matrix.csv")


def date_analysis(df):
    print("\n" + "=" * 60)
    print("5. DATE ANALYSIS")
    print("=" * 60)

    if "date" not in df.columns:
        print("Date column not found.")
        return

    temp = df.copy()

    temp["date"] = pd.to_datetime(temp["date"], errors="coerce")

    print("\nDate Range:")
    print("Start:", temp["date"].min())
    print("End:", temp["date"].max())

    print("\nRecords per Month:")
    monthly_counts = (
        temp.groupby(temp["date"].dt.to_period("M"))
        .size()
    )

    print(monthly_counts)


def save_plots(df):
    print("\n" + "=" * 60)
    print("6. GENERATING VISUALIZATIONS")
    print("=" * 60)

    numeric_cols = df.select_dtypes(include="number").columns.tolist()

    # Numerical feature distributions
    for col in numeric_cols:
        plt.figure(figsize=(8, 5))

        df[col].dropna().hist(bins=30)

        plt.title(f"Distribution of {col}")
        plt.xlabel(col)
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(PLOT_DIR / f"{col}_distribution.png")
        plt.close()

    # Target distribution
    if "spoilage_pct" in df.columns:
        plt.figure(figsize=(8, 5))

        df["spoilage_pct"].dropna().hist(bins=30)

        plt.title("Distribution of Spoilage Percentage")
        plt.xlabel("Spoilage (%)")
        plt.ylabel("Frequency")
        plt.tight_layout()

        plt.savefig(PLOT_DIR / "spoilage_distribution.png")
        plt.close()

    # Crop-wise target comparison
    if {"crop", "spoilage_pct"}.issubset(df.columns):
        plt.figure(figsize=(8, 5))

        df.boxplot(column="spoilage_pct", by="crop")

        plt.title("Spoilage by Crop")
        plt.suptitle("")
        plt.xlabel("Crop")
        plt.ylabel("Spoilage (%)")
        plt.tight_layout()

        plt.savefig(PLOT_DIR / "spoilage_by_crop.png")
        plt.close()

    # Chamber-wise target comparison
    if {"chamber", "spoilage_pct"}.issubset(df.columns):
        plt.figure(figsize=(8, 5))

        df.boxplot(column="spoilage_pct", by="chamber")

        plt.title("Spoilage by Chamber")
        plt.suptitle("")
        plt.xlabel("Chamber")
        plt.ylabel("Spoilage (%)")
        plt.tight_layout()

        plt.savefig(PLOT_DIR / "spoilage_by_chamber.png")
        plt.close()

    # Correlation heatmap
    numeric_df = df.select_dtypes(include="number")

    if len(numeric_df.columns) >= 2:
        correlation = numeric_df.corr()

        plt.figure(figsize=(10, 8))

        plt.imshow(correlation, interpolation="nearest")
        plt.xticks(
            range(len(correlation.columns)),
            correlation.columns,
            rotation=90
        )
        plt.yticks(
            range(len(correlation.columns)),
            correlation.columns
        )

        plt.colorbar(label="Correlation")

        plt.title("Numerical Feature Correlation")
        plt.tight_layout()

        plt.savefig(PLOT_DIR / "correlation_heatmap.png")
        plt.close()

    # Monthly spoilage trend
    if {"date", "spoilage_pct"}.issubset(df.columns):
        temp = df.copy()
        temp["date"] = pd.to_datetime(temp["date"], errors="coerce")

        monthly_spoilage = (
            temp.dropna(subset=["date"])
            .groupby(temp["date"].dt.to_period("M"))["spoilage_pct"]
            .mean()
        )

        if not monthly_spoilage.empty:
            plt.figure(figsize=(10, 5))

            monthly_spoilage.plot(marker="o")

            plt.title("Monthly Average Spoilage Trend")
            plt.xlabel("Month")
            plt.ylabel("Average Spoilage (%)")
            plt.xticks(rotation=45)
            plt.tight_layout()

            plt.savefig(PLOT_DIR / "monthly_spoilage_trend.png")
            plt.close()

    print(f"Plots saved in: {PLOT_DIR}")


def save_summary(df):
    REPORT_DIR.mkdir(parents=True, exist_ok=True)

    summary_path = REPORT_DIR / "numerical_summary.csv"

    df.describe().to_csv(summary_path)

    print(f"\nNumerical summary saved: {summary_path}")


def run_eda():
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    PLOT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_train_data()

    basic_overview(df)
    categorical_analysis(df)
    spoilage_analysis(df)
    correlation_analysis(df)
    date_analysis(df)
    save_plots(df)
    save_summary(df)

    print("\n" + "=" * 60)
    print("EDA COMPLETED SUCCESSFULLY")
    print("=" * 60)


if __name__ == "__main__":
    run_eda()



"python -m src.mp142.stage1.eda"
