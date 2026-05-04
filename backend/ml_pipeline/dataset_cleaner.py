"""
dataset_cleaner.py  -  Fake Profile Detector
---------------------------------------------
Loads the Kaggle raw CSV data (train.csv & test.csv),
handles missing values, and formats columns into a
consistent naming convention for downstream processing.

Dataset: "Instagram Fake Spammer Genuine Accounts"
Source:  https://www.kaggle.com/datasets/free4ever1/instagram-fake-spammer-genuine-accounts

Usage:
    python dataset_cleaner.py
"""

import pandas as pd
import numpy as np
import os
import sys

# -- Paths -----------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PARENT_DIR = os.path.dirname(BASE_DIR)

TRAIN_PATH = os.path.join(PARENT_DIR, "train.csv")
TEST_PATH = os.path.join(PARENT_DIR, "test.csv")


# -- Column name mapping ---------------------------------------------------
# Kaggle columns --> clean snake_case names
COLUMN_MAP = {
    "profile pic":           "profile_pic",
    "nums/length username":  "nums_ratio_username",
    "fullname words":        "fullname_words",
    "nums/length fullname":  "nums_ratio_fullname",
    "name==username":        "name_eq_username",
    "description length":    "description_length",
    "external URL":          "external_url",
    "private":               "private",
    "#posts":                "num_posts",
    "#followers":            "num_followers",
    "#follows":              "num_follows",
    "fake":                  "fake",
}


def load_data():
    """
    Load train.csv and test.csv from the parent directory.
    Returns both DataFrames separately (train, test).
    """
    # Verify files exist
    for path, name in [(TRAIN_PATH, "train.csv"), (TEST_PATH, "test.csv")]:
        if not os.path.exists(path):
            print(f"ERROR: {name} not found at {path}")
            sys.exit(1)

    train_df = pd.read_csv(TRAIN_PATH)
    test_df = pd.read_csv(TEST_PATH)

    print(f"Loaded train.csv : {train_df.shape[0]} rows x {train_df.shape[1]} cols")
    print(f"Loaded test.csv  : {test_df.shape[0]} rows x {test_df.shape[1]} cols")

    return train_df, test_df


def rename_columns(df):
    """Rename Kaggle columns to clean snake_case format."""
    df = df.rename(columns=COLUMN_MAP)
    return df


def handle_missing_values(df):
    """
    Handle any missing / null values.

    Strategy:
      - Numeric columns: fill with 0 (missing = no activity)
      - Binary columns:  fill with 0 (missing = feature absent)
    """
    missing_count = df.isnull().sum().sum()

    if missing_count > 0:
        print(f"  Found {missing_count} missing values:")
        for col in df.columns:
            n = df[col].isnull().sum()
            if n > 0:
                print(f"    {col}: {n}")

        # All columns in this dataset are numeric, fill with 0
        df = df.fillna(0)
        print(f"  Filled all missing values with 0")
    else:
        print("  No missing values found")

    return df


def remove_duplicates(df):
    """Remove exact duplicate rows."""
    before = len(df)
    df = df.drop_duplicates(keep="first").reset_index(drop=True)
    removed = before - len(df)

    if removed > 0:
        print(f"  Removed {removed} duplicate rows")
    else:
        print("  No duplicates found")

    return df


def validate_data(df, label=""):
    """Print a quick summary of the cleaned DataFrame."""
    print(f"\n  [{label}] Summary:")
    print(f"    Shape   : {df.shape}")
    print(f"    Columns : {list(df.columns)}")
    print(f"    Nulls   : {df.isnull().sum().sum()}")
    if "fake" in df.columns:
        real = (df["fake"] == 0).sum()
        fake = (df["fake"] == 1).sum()
        print(f"    Real(0) : {real}  |  Fake(1) : {fake}")


def clean_dataset():
    """
    Full cleaning pipeline.
    Returns cleaned (train_df, test_df).
    """
    print("=" * 55)
    print("  DATASET CLEANER - Fake Profile Detector")
    print("=" * 55)

    # Step 1: Load
    print("\n[1] Loading data...")
    train_df, test_df = load_data()

    # Step 2: Rename columns
    print("\n[2] Renaming columns...")
    train_df = rename_columns(train_df)
    test_df = rename_columns(test_df)
    print(f"  Columns: {list(train_df.columns)}")

    # Step 3: Handle missing values
    print("\n[3] Handling missing values...")
    print("  Train:")
    train_df = handle_missing_values(train_df)
    print("  Test:")
    test_df = handle_missing_values(test_df)

    # Step 4: Remove duplicates
    print("\n[4] Removing duplicates...")
    print("  Train:")
    train_df = remove_duplicates(train_df)
    print("  Test:")
    test_df = remove_duplicates(test_df)

    # Step 5: Validate
    print("\n[5] Validation:")
    validate_data(train_df, "TRAIN")
    validate_data(test_df, "TEST")

    print("\n" + "=" * 55)
    print("  Cleaning complete!")
    print("=" * 55)

    return train_df, test_df


if __name__ == "__main__":
    clean_dataset()
