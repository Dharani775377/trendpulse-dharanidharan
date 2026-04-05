# task2_data_cleaning.py
# TrendPulse - Task 2: Clean the collected data and save as CSV
# Author: [dharanidharan]
# Description: Reads the most recent trends JSON file produced by Task 1,
#              applies a series of cleaning steps with Pandas, and saves
#              the result as a dated CSV file in the data/ folder.

import os
import json
import glob
import pandas as pd
from datetime import datetime


# ─────────────────────────────────────────────
# CONFIGURATION
# ─────────────────────────────────────────────

# Folder where Task 1 saves its JSON output (and where we'll write our CSV)
DATA_DIR = "data"

# Valid category names — rows with anything else are dropped
VALID_CATEGORIES = {"technology", "worldnews", "sports", "science", "entertainment"}

# Minimum score a story must have to be kept
MIN_SCORE = 1

# Maximum length we allow for a title (characters); longer ones are truncated
MAX_TITLE_LEN = 200


# ─────────────────────────────────────────────
# STEP 1: FIND AND LOAD THE LATEST JSON FILE
# ─────────────────────────────────────────────

def load_latest_json():
    """
    Looks for files matching data/trends_*.json and loads the most recent one.
    Returns a Pandas DataFrame, or raises FileNotFoundError if none exist.
    """
    pattern = os.path.join(DATA_DIR, "trends_*.json")
    matches = sorted(glob.glob(pattern))          # sort alphabetically → latest last

    if not matches:
        raise FileNotFoundError(
            f"No JSON files found in '{DATA_DIR}/'. Run task1_data_collection.py first."
        )

    latest = matches[-1]
    print(f"Loading: {latest}")

    with open(latest, "r", encoding="utf-8") as f:
        raw = json.load(f)

    df = pd.DataFrame(raw)
    print(f"  Loaded {len(df)} rows, {len(df.columns)} columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────────
# STEP 2: ENFORCE EXPECTED COLUMNS
# ─────────────────────────────────────────────

def enforce_columns(df):
    """
    Ensures the DataFrame has exactly the 7 columns Task 1 should produce.
    Missing columns are added (filled with NaN); unexpected extras are dropped.
    """
    expected = ["post_id", "title", "category", "score", "num_comments",
                "author", "collected_at"]

    # Add any columns that are missing
    for col in expected:
        if col not in df.columns:
            print(f"  [warn] Missing column '{col}' — adding as NaN")
            df[col] = pd.NA

    # Keep only the expected columns (in order)
    df = df[expected]
    return df


# ─────────────────────────────────────────────
# STEP 3: DEDUPLICATE
# ─────────────────────────────────────────────

def deduplicate(df):
    """
    Removes rows with duplicate post_id values, keeping the first occurrence.
    Also drops rows where post_id is null.
    """
    before = len(df)
    df = df.dropna(subset=["post_id"])
    df = df.drop_duplicates(subset=["post_id"], keep="first")
    removed = before - len(df)
    if removed:
        print(f"  Deduplication removed {removed} row(s).")
    return df


# ─────────────────────────────────────────────
# STEP 4: FIX DATA TYPES
# ─────────────────────────────────────────────

def fix_dtypes(df):
    """
    Casts columns to their proper types:
      - post_id     → int   (HN IDs are always integers)
      - score       → int
      - num_comments→ int
      - collected_at→ datetime
    Rows that cannot be coerced are set to NaN (errors='coerce').
    """
    df["post_id"]      = pd.to_numeric(df["post_id"],      errors="coerce").astype("Int64")
    df["score"]        = pd.to_numeric(df["score"],        errors="coerce").astype("Int64")
    df["num_comments"] = pd.to_numeric(df["num_comments"], errors="coerce").astype("Int64")
    df["collected_at"] = pd.to_datetime(df["collected_at"], errors="coerce")

    print(f"  Data types fixed.")
    return df


# ─────────────────────────────────────────────
# STEP 5: HANDLE MISSING VALUES
# ─────────────────────────────────────────────

def handle_missing(df):
    """
    Fills or drops missing values:
      - title / author / category: fill blanks with 'unknown'
      - score / num_comments: fill NaN with 0
      - Rows where post_id or collected_at is still NaN are dropped entirely
    """
    before = len(df)

    df["title"]    = df["title"].fillna("unknown").str.strip()
    df["author"]   = df["author"].fillna("unknown").str.strip()
    df["category"] = df["category"].fillna("unknown").str.strip()

    df["score"]        = df["score"].fillna(0)
    df["num_comments"] = df["num_comments"].fillna(0)

    # Rows with no ID or no timestamp are not useful
    df = df.dropna(subset=["post_id", "collected_at"])

    removed = before - len(df)
    if removed:
        print(f"  Missing-value cleanup dropped {removed} row(s).")
    return df


# ─────────────────────────────────────────────
# STEP 6: VALIDATE CATEGORY VALUES
# ─────────────────────────────────────────────

def validate_categories(df):
    """
    Drops rows whose category is not in VALID_CATEGORIES.
    (Catches 'unknown' filled above, plus any unexpected values.)
    """
    before = len(df)
    df = df[df["category"].isin(VALID_CATEGORIES)]
    removed = before - len(df)
    if removed:
        print(f"  Category validation dropped {removed} row(s) with invalid categories.")
    return df


# ─────────────────────────────────────────────
# STEP 7: FILTER BY MINIMUM SCORE
# ─────────────────────────────────────────────

def filter_by_score(df):
    """
    Removes stories whose score is below MIN_SCORE.
    Score of 0 usually means the story failed to load properly.
    """
    before = len(df)
    df = df[df["score"] >= MIN_SCORE]
    removed = before - len(df)
    if removed:
        print(f"  Score filter removed {removed} row(s) with score < {MIN_SCORE}.")
    return df


# ─────────────────────────────────────────────
# STEP 8: CLEAN THE TITLE TEXT
# ─────────────────────────────────────────────

def clean_titles(df):
    """
    Applies lightweight text normalisation to the title column:
      1. Strip leading/trailing whitespace
      2. Collapse multiple internal spaces to one
      3. Truncate titles longer than MAX_TITLE_LEN characters
    """
    df["title"] = (
        df["title"]
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)   # collapse whitespace
        .str[:MAX_TITLE_LEN]                    # truncate long titles
    )
    print(f"  Title text cleaned.")
    return df


# ─────────────────────────────────────────────
# STEP 9: RESET INDEX AND SORT
# ─────────────────────────────────────────────

def finalise(df):
    """
    Sorts the cleaned data by category then by score (descending),
    and resets the index so row numbers are contiguous from 0.
    """
    df = (
        df
        .sort_values(["category", "score"], ascending=[True, False])
        .reset_index(drop=True)
    )
    print(f"  Sorted by category + score descending.")
    return df


# ─────────────────────────────────────────────
# STEP 10: SAVE AS CSV
# ─────────────────────────────────────────────

def save_to_csv(df):
    """
    Writes the cleaned DataFrame to data/cleaned_trends_YYYYMMDD.csv.
    collected_at is formatted as a readable string before writing.
    Returns the output file path.
    """
    os.makedirs(DATA_DIR, exist_ok=True)

    date_str = datetime.now().strftime("%Y%m%d")
    filename = os.path.join(DATA_DIR, f"cleaned_trends_{date_str}.csv")

    # Convert datetime back to a readable string for the CSV
    df_out = df.copy()
    df_out["collected_at"] = df_out["collected_at"].dt.strftime("%Y-%m-%d %H:%M:%S")

    df_out.to_csv(filename, index=False, encoding="utf-8")
    print(f"\nSaved {len(df_out)} cleaned rows to {filename}")
    return filename


# ─────────────────────────────────────────────
# STEP 11: PRINT A SUMMARY
# ─────────────────────────────────────────────

def print_summary(df):
    """
    Prints a quick quality report: row counts per category,
    score statistics, and null-value counts.
    """
    print("\n── Cleaning Summary ────────────────────────────")
    print(f"Total rows:  {len(df)}")

    print("\nRows per category:")
    counts = df["category"].value_counts().sort_index()
    for cat, n in counts.items():
        print(f"  {cat:<15} {n}")

    print("\nScore statistics:")
    print(df["score"].describe().to_string())

    null_counts = df.isnull().sum()
    if null_counts.any():
        print("\nRemaining nulls:")
        print(null_counts[null_counts > 0].to_string())
    else:
        print("\nNo nulls remaining ✓")
    print("────────────────────────────────────────────────")


# ─────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────

def clean_pipeline():
    """
    Runs all cleaning steps in order and returns the output CSV path.
    """
    print("=== TrendPulse — Task 2: Data Cleaning ===\n")

    # 1. Load
    df = load_latest_json()

    print("\nCleaning steps:")

    # 2–9. Clean
    df = enforce_columns(df)
    df = deduplicate(df)
    df = fix_dtypes(df)
    df = handle_missing(df)
    df = validate_categories(df)
    df = filter_by_score(df)
    df = clean_titles(df)
    df = finalise(df)

    # 10. Save
    output_path = save_to_csv(df)

    # 11. Summary
    print_summary(df)

    return output_path


# ─────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────

if __name__ == "__main__":
    clean_pipeline()