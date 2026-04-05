# task3_data_analysis.py
# TrendPulse - Task 3: Analyse cleaned trending data with NumPy and Pandas
# Author: [dharanidharan]
# Description: Loads the cleaned CSV from Task 2 and produces a multi-section
#              analysis report: descriptive stats, category breakdowns, engagement
#              metrics, outlier detection, correlation, and top-story rankings.
#              Results are printed to the console and saved to data/analysis_YYYYMMDD.txt

import os
import glob
import numpy as np
import pandas as pd
from datetime import datetime


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

DATA_DIR = "data"

# Z-score threshold above which a story is flagged as an outlier
OUTLIER_Z = 2.0

# Number of top stories to show in rankings
TOP_N = 5


# ─────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────

def section(title):
    """Prints a formatted section header."""
    bar = "─" * 52
    print(f"\n{bar}")
    print(f"  {title}")
    print(bar)


def fmt(value, decimals=2):
    """Formats a number to a fixed number of decimal places."""
    return f"{value:,.{decimals}f}"


# ─────────────────────────────────────────────
# STEP 1: LOAD CLEANED CSV
# ─────────────────────────────────────────────

def load_cleaned_csv():
    """
    Finds the most recent cleaned_trends_*.csv in the data/ folder and loads it.
    Parses collected_at as a datetime column.
    Raises FileNotFoundError if no file exists.
    """
    pattern = os.path.join(DATA_DIR, "cleaned_trends_*.csv")
    matches = sorted(glob.glob(pattern))

    if not matches:
        raise FileNotFoundError(
            f"No cleaned CSV found in '{DATA_DIR}/'. Run task2_data_cleaning.py first."
        )

    latest = matches[-1]
    print(f"Loading: {latest}")

    df = pd.read_csv(latest, parse_dates=["collected_at"])
    print(f"  {len(df)} rows × {len(df.columns)} columns loaded.\n")
    return df


# ─────────────────────────────────────────────
# STEP 2: DATASET OVERVIEW
# ─────────────────────────────────────────────

def overview(df):
    """
    Prints basic shape, column dtypes, and null counts.
    Gives a quick sanity check that the CSV loaded correctly.
    """
    section("1. Dataset Overview")

    print(f"  Rows        : {len(df)}")
    print(f"  Columns     : {list(df.columns)}")

    print("\n  Column dtypes:")
    for col, dtype in df.dtypes.items():
        print(f"    {col:<15} {dtype}")

    null_counts = df.isnull().sum()
    if null_counts.any():
        print("\n  Nulls remaining:")
        for col, n in null_counts[null_counts > 0].items():
            print(f"    {col:<15} {n}")
    else:
        print("\n  Nulls: none ✓")

    print(f"\n  Collection window:")
    print(f"    Earliest : {df['collected_at'].min()}")
    print(f"    Latest   : {df['collected_at'].max()}")


# ─────────────────────────────────────────────
# STEP 3: GLOBAL DESCRIPTIVE STATISTICS
# ─────────────────────────────────────────────

def descriptive_stats(df):
    """
    Uses NumPy to compute global descriptive statistics for score and num_comments.
    Covers mean, median, std dev, variance, min/max, IQR, and skewness.
    """
    section("2. Global Descriptive Statistics")

    for col in ["score", "num_comments"]:
        values = df[col].dropna().to_numpy(dtype=float)

        mean    = np.mean(values)
        median  = np.median(values)
        std     = np.std(values, ddof=1)          # sample std dev
        var     = np.var(values, ddof=1)          # sample variance
        minimum = np.min(values)
        maximum = np.max(values)
        q1      = np.percentile(values, 25)
        q3      = np.percentile(values, 75)
        iqr     = q3 - q1
        skew    = (3 * (mean - median)) / std if std != 0 else 0  # Pearson's skewness

        print(f"\n  {col.upper()}")
        print(f"    Count    : {len(values)}")
        print(f"    Mean     : {fmt(mean)}")
        print(f"    Median   : {fmt(median)}")
        print(f"    Std Dev  : {fmt(std)}")
        print(f"    Variance : {fmt(var)}")
        print(f"    Min      : {fmt(minimum, 0)}")
        print(f"    Max      : {fmt(maximum, 0)}")
        print(f"    Q1       : {fmt(q1)}")
        print(f"    Q3       : {fmt(q3)}")
        print(f"    IQR      : {fmt(iqr)}")
        print(f"    Skewness : {fmt(skew)}  {'(right-skewed)' if skew > 0.5 else '(left-skewed)' if skew < -0.5 else '(roughly symmetric)'}")


# ─────────────────────────────────────────────
# STEP 4: PER-CATEGORY BREAKDOWN
# ─────────────────────────────────────────────

def category_breakdown(df):
    """
    Groups stories by category and reports:
      - story count and share of total
      - mean and median score
      - mean and median comment count
      - total score (proxy for cumulative interest)
    """
    section("3. Per-Category Breakdown")

    total = len(df)

    agg = (
        df.groupby("category")
        .agg(
            count        = ("post_id",      "count"),
            mean_score   = ("score",        "mean"),
            median_score = ("score",        "median"),
            mean_comments= ("num_comments", "mean"),
            med_comments = ("num_comments", "median"),
            total_score  = ("score",        "sum"),
        )
        .sort_values("mean_score", ascending=False)
    )

    agg["pct_of_total"] = (agg["count"] / total * 100).round(1)

    print(f"\n  {'Category':<15} {'Count':>6} {'Share':>7} {'AvgScore':>9} {'MedScore':>9} "
          f"{'AvgCmts':>8} {'MedCmts':>8} {'TotalScore':>11}")
    print(f"  {'-'*15} {'-'*6} {'-'*7} {'-'*9} {'-'*9} {'-'*8} {'-'*8} {'-'*11}")

    for cat, row in agg.iterrows():
        print(
            f"  {cat:<15} {int(row['count']):>6} {row['pct_of_total']:>6.1f}% "
            f"{row['mean_score']:>9.1f} {row['median_score']:>9.1f} "
            f"{row['mean_comments']:>8.1f} {row['med_comments']:>8.1f} "
            f"{int(row['total_score']):>11,}"
        )

    # Winner callouts
    print(f"\n  Highest avg score   : {agg['mean_score'].idxmax()} "
          f"({fmt(agg['mean_score'].max())})")
    print(f"  Most stories        : {agg['count'].idxmax()} "
          f"({int(agg['count'].max())} stories)")
    print(f"  Most comments (avg) : {agg['mean_comments'].idxmax()} "
          f"({fmt(agg['mean_comments'].max())})")


# ─────────────────────────────────────────────
# STEP 5: ENGAGEMENT METRICS
# ─────────────────────────────────────────────

def engagement_metrics(df):
    """
    Derives two engagement metrics using NumPy:
      1. engagement_ratio  = num_comments / score  (comment density per upvote)
      2. engagement_index  = (score + num_comments) / 2  (simple composite score)
    Reports these globally and per category.
    """
    section("4. Engagement Metrics")

    # Avoid division by zero — replace 0 scores with NaN for the ratio
    df = df.copy()
    df["engagement_ratio"] = np.where(
        df["score"] > 0,
        df["num_comments"] / df["score"],
        np.nan
    )
    df["engagement_index"] = (df["score"] + df["num_comments"]) / 2.0

    # Global stats
    ratio_vals = df["engagement_ratio"].dropna().to_numpy()
    index_vals = df["engagement_index"].to_numpy()

    print(f"\n  Engagement Ratio  (comments ÷ score)")
    print(f"    Mean   : {fmt(np.mean(ratio_vals))}")
    print(f"    Median : {fmt(np.median(ratio_vals))}")
    print(f"    Max    : {fmt(np.max(ratio_vals))}")

    print(f"\n  Engagement Index  ((score + comments) / 2)")
    print(f"    Mean   : {fmt(np.mean(index_vals))}")
    print(f"    Median : {fmt(np.median(index_vals))}")
    print(f"    Max    : {fmt(np.max(index_vals))}")

    # Per-category
    cat_agg = (
        df.groupby("category")
        .agg(
            avg_ratio = ("engagement_ratio", "mean"),
            avg_index = ("engagement_index", "mean"),
        )
        .sort_values("avg_index", ascending=False)
    )

    print(f"\n  Per-category averages:")
    print(f"  {'Category':<15} {'Avg Ratio':>10} {'Avg Index':>10}")
    print(f"  {'-'*15} {'-'*10} {'-'*10}")
    for cat, row in cat_agg.iterrows():
        print(f"  {cat:<15} {row['avg_ratio']:>10.3f} {row['avg_index']:>10.1f}")

    return df   # return df with new metric columns for downstream steps


# ─────────────────────────────────────────────
# STEP 6: OUTLIER DETECTION (Z-SCORE)
# ─────────────────────────────────────────────

def detect_outliers(df):
    """
    Flags stories whose score or num_comments z-score exceeds OUTLIER_Z.
    Uses NumPy to compute z-scores manually (no scipy needed).
    Reports the count and lists the top outliers.
    """
    section("5. Outlier Detection (Z-Score Method)")

    results = {}

    for col in ["score", "num_comments"]:
        values = df[col].to_numpy(dtype=float)
        mean = np.mean(values)
        std  = np.std(values, ddof=1)

        z_scores = np.abs((values - mean) / std) if std > 0 else np.zeros_like(values)
        df = df.copy()
        df[f"z_{col}"] = z_scores

        outliers = df[z_scores > OUTLIER_Z].sort_values(col, ascending=False)
        results[col] = outliers

        print(f"\n  {col.upper()}  (threshold: |z| > {OUTLIER_Z})")
        print(f"    Outliers found: {len(outliers)} of {len(df)} stories "
              f"({len(outliers)/len(df)*100:.1f}%)")

        if not outliers.empty:
            print(f"    {'Title':<55} {'Value':>7} {'Z':>6}")
            print(f"    {'-'*55} {'-'*7} {'-'*6}")
            for _, row in outliers.head(TOP_N).iterrows():
                title_trunc = str(row["title"])[:54]
                print(f"    {title_trunc:<55} {int(row[col]):>7,} {row[f'z_{col}']:>6.2f}")

    return df


# ─────────────────────────────────────────────
# STEP 7: CORRELATION ANALYSIS
# ─────────────────────────────────────────────

def correlation_analysis(df):
    """
    Computes Pearson correlation between score and num_comments:
      - Globally across all stories
      - Per category using Pandas groupby + NumPy corrcoef
    Interprets the coefficient with a plain-English label.
    """
    section("6. Correlation Analysis")

    def interpret(r):
        r = abs(r)
        if r >= 0.7:  return "strong"
        if r >= 0.4:  return "moderate"
        if r >= 0.2:  return "weak"
        return "negligible"

    scores   = df["score"].to_numpy(dtype=float)
    comments = df["num_comments"].to_numpy(dtype=float)
    r_matrix = np.corrcoef(scores, comments)
    r_global = r_matrix[0, 1]

    print(f"\n  Global Pearson r (score vs comments): {fmt(r_global, 4)}")
    print(f"  Interpretation: {interpret(r_global)} {'positive' if r_global >= 0 else 'negative'} correlation")

    print(f"\n  Per-category Pearson r:")
    print(f"  {'Category':<15} {'r':>8}  {'Interpretation'}")
    print(f"  {'-'*15} {'-'*8}  {'-'*25}")

    for cat, group in df.groupby("category"):
        if len(group) < 3:
            print(f"  {cat:<15} {'N/A':>8}  (too few rows)")
            continue
        s = group["score"].to_numpy(dtype=float)
        c = group["num_comments"].to_numpy(dtype=float)
        r = np.corrcoef(s, c)[0, 1]
        direction = "positive" if r >= 0 else "negative"
        print(f"  {cat:<15} {fmt(r, 4):>8}  {interpret(r)} {direction}")


# ─────────────────────────────────────────────
# STEP 8: TOP STORIES PER CATEGORY
# ─────────────────────────────────────────────

def top_stories(df):
    """
    For each category, lists the TOP_N stories sorted by score descending.
    Also shows a global top-10 across all categories.
    """
    section(f"7. Top {TOP_N} Stories per Category")

    for cat in sorted(df["category"].unique()):
        subset = df[df["category"] == cat].nlargest(TOP_N, "score")
        print(f"\n  [{cat.upper()}]")
        print(f"  {'#':<3} {'Score':>6} {'Comments':>9}  Title")
        print(f"  {'─'*3} {'─'*6} {'─'*9}  {'─'*50}")
        for rank, (_, row) in enumerate(subset.iterrows(), 1):
            title = str(row["title"])[:60]
            print(f"  {rank:<3} {int(row['score']):>6,} {int(row['num_comments']):>9,}  {title}")

    section(f"8. Global Top {TOP_N * 2} Stories (All Categories)")
    top_global = df.nlargest(TOP_N * 2, "score")[
        ["rank_col" if "rank_col" in df.columns else "score",
         "score", "num_comments", "category", "title"]
    ] if False else df.nlargest(TOP_N * 2, "score")

    print(f"\n  {'#':<3} {'Score':>6} {'Comments':>9} {'Category':<15}  Title")
    print(f"  {'─'*3} {'─'*6} {'─'*9} {'─'*15}  {'─'*50}")
    for rank, (_, row) in enumerate(top_global.iterrows(), 1):
        title = str(row["title"])[:50]
        print(f"  {rank:<3} {int(row['score']):>6,} {int(row['num_comments']):>9,} "
              f"{row['category']:<15}  {title}")


# ─────────────────────────────────────────────
# STEP 9: SCORE DISTRIBUTION BUCKETS
# ─────────────────────────────────────────────

def score_distribution(df):
    """
    Bins stories into score ranges using NumPy's digitize function.
    Gives a sense of the distribution shape without needing a plot.
    """
    section("9. Score Distribution Buckets")

    bins   = [0, 10, 50, 100, 200, 500, np.inf]
    labels = ["1–10", "11–50", "51–100", "101–200", "201–500", "500+"]

    scores = df["score"].to_numpy(dtype=float)
    bucket_idx = np.digitize(scores, bins) - 1   # 0-based bucket index
    bucket_idx = np.clip(bucket_idx, 0, len(labels) - 1)

    print(f"\n  {'Range':<12} {'Count':>6} {'Share':>7}  Bar")
    print(f"  {'─'*12} {'─'*6} {'─'*7}  {'─'*30}")

    for i, label in enumerate(labels):
        count = int(np.sum(bucket_idx == i))
        pct   = count / len(scores) * 100
        bar   = "█" * int(pct / 2)
        print(f"  {label:<12} {count:>6} {pct:>6.1f}%  {bar}")


# ─────────────────────────────────────────────
# STEP 10: SAVE REPORT TO TEXT FILE
# ─────────────────────────────────────────────

def save_report(report_lines):
    """
    Writes all printed output (captured as a list of strings) to
    data/analysis_YYYYMMDD.txt for later reference.
    """
    os.makedirs(DATA_DIR, exist_ok=True)
    date_str  = datetime.now().strftime("%Y%m%d")
    filename  = os.path.join(DATA_DIR, f"analysis_{date_str}.txt")

    with open(filename, "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    print(f"\n  Report saved to {filename}")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def analyse():
    """Runs the full analysis pipeline."""
    import io, sys

    # Tee stdout so we can both print AND capture for the saved report
    buffer = io.StringIO()
    original_stdout = sys.stdout

    class Tee:
        def write(self, msg):
            original_stdout.write(msg)
            buffer.write(msg)
        def flush(self):
            original_stdout.flush()

    sys.stdout = Tee()

    print("=" * 54)
    print("  TrendPulse — Task 3: Data Analysis")
    print(f"  Run at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 54)

    df = load_cleaned_csv()

    overview(df)
    descriptive_stats(df)
    category_breakdown(df)
    df = engagement_metrics(df)
    df = detect_outliers(df)
    correlation_analysis(df)
    top_stories(df)
    score_distribution(df)

    # Restore stdout and save report
    sys.stdout = original_stdout
    save_report(buffer.getvalue().splitlines())

    print("\nAnalysis complete.")


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    analyse()