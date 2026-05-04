"""
features.py  -  Fake Profile Detector
---------------------------------------
Computes additional features from the cleaned Kaggle data
to boost model performance.

The Kaggle dataset already provides pre-computed features:
  - nums_ratio_username, nums_ratio_fullname (digit ratios)
  - description_length (bio length)
  - fullname_words (word count in name)

This module adds derived features on top:
  - Follower/following ratios
  - Engagement indicators
  - Log-transformed counts

Usage:
    python features.py
"""

import pandas as pd
import numpy as np
import os
import sys

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# -- Original Kaggle features (after cleaning) ----------------------------
BASE_FEATURES = [
    "profile_pic",
    "nums_ratio_username",
    "fullname_words",
    "nums_ratio_fullname",
    "name_eq_username",
    "description_length",
    "external_url",
    "private",
    "num_posts",
    "num_followers",
    "num_follows",
]


def compute_follower_ratios(df):
    """
    Compute follower/following ratio features.

    Fake accounts typically follow thousands but have very few followers.
    These ratios capture that imbalance.
    """
    followers = df["num_followers"].astype(float)
    follows = df["num_follows"].astype(float)
    posts = df["num_posts"].astype(float)

    # followers / following ratio (add 1 to avoid div by zero)
    df["follower_follow_ratio"] = followers / (follows + 1)

    # inverse: following / followers
    df["follow_follower_ratio"] = follows / (followers + 1)

    # posts per follower
    df["posts_per_follower"] = posts / (followers + 1)

    return df


def compute_log_features(df):
    """
    Log-transform skewed count features.
    Reduces the effect of outliers (accounts with millions of followers).
    """
    df["followers_log"] = np.log1p(df["num_followers"])
    df["follows_log"] = np.log1p(df["num_follows"])
    df["posts_log"] = np.log1p(df["num_posts"])

    return df


def compute_activity_features(df):
    """
    Binary activity indicators and engagement signals.
    """
    # Has zero posts (common in fake/bot accounts)
    df["has_zero_posts"] = (df["num_posts"] == 0).astype(int)

    # Has no description / empty bio
    df["has_no_bio"] = (df["description_length"] == 0).astype(int)

    # Profile completeness score (0.0 to 1.0)
    has_bio = (df["description_length"] > 0).astype(float)
    has_posts = (df["num_posts"] > 0).astype(float)
    has_pic = df["profile_pic"].astype(float)
    has_url = df["external_url"].astype(float)

    df["profile_completeness"] = (
        has_bio * 0.30
        + has_posts * 0.30
        + has_pic * 0.25
        + has_url * 0.15
    )

    return df


# -- Final feature list for model training ---------------------------------

# All features the model will use (base + engineered)
FEATURE_COLUMNS = (
    BASE_FEATURES
    + [
        # Follower ratios
        "follower_follow_ratio",
        "follow_follower_ratio",
        "posts_per_follower",
        # Log features
        "followers_log",
        "follows_log",
        "posts_log",
        # Activity features
        "has_zero_posts",
        "has_no_bio",
        "profile_completeness",
    ]
)

TARGET_COLUMN = "fake"


def get_feature_columns():
    """Return the list of feature column names for model training."""
    return FEATURE_COLUMNS.copy()


def get_target_column():
    """Return the target column name."""
    return TARGET_COLUMN


def engineer_features(df):
    """
    Full feature engineering pipeline.
    Takes a cleaned DataFrame, returns it with engineered features appended.
    """
    print("\n[Feature Engineering]")
    print(f"  Input shape: {df.shape}")

    df = compute_follower_ratios(df)
    print("  + follower_follow_ratio, follow_follower_ratio, posts_per_follower")

    df = compute_log_features(df)
    print("  + followers_log, follows_log, posts_log")

    df = compute_activity_features(df)
    print("  + has_zero_posts, has_no_bio, profile_completeness")

    total = len(FEATURE_COLUMNS)
    print(f"  Total features: {total} ({len(BASE_FEATURES)} base + {total - len(BASE_FEATURES)} engineered)")
    print(f"  Output shape: {df.shape}")

    return df


if __name__ == "__main__":
    # Quick standalone test
    sys.path.insert(0, BASE_DIR)
    from dataset_cleaner import clean_dataset

    train_df, test_df = clean_dataset()

    print("\n--- Engineering TRAIN features ---")
    train_df = engineer_features(train_df)

    print("\n--- Engineering TEST features ---")
    test_df = engineer_features(test_df)

    print(f"\nFeature columns ({len(FEATURE_COLUMNS)}):")
    for i, col in enumerate(FEATURE_COLUMNS, 1):
        print(f"  {i:2d}. {col}")
