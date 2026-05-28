# IU International University Machine Learning Case Study
# Goal:
# Clean and normalize the dataset before clustering

import pandas as pd

# 1) DEFINE COMMON ANSWERS
YES = {"yes", "y", "true", "1"}
NO = {"no", "n", "false", "0"}
UNKNOWN = {"not sure", "maybe", "unsure"}

# 2) NORMALIZE TEXT VALUES
def normalize_text(df):
    df = df.copy()

    for col in df.select_dtypes(include="object"):
        df[col] = (
            df[col]
            .astype("string")
            .str.lower()
            .str.strip()
            .replace({"": pd.NA})
        )
    return df

# 3) NORMALIZE YES / NO VALUES
def normalize_binary_values(df):
    df = df.copy()
    def normalize(x):
        if x in YES:
            return "yes"
        if x in NO:
            return "no"
        if x in UNKNOWN:
            return "unknown"
        return x

    for col in df.select_dtypes(include="object"):
        ratio = df[col].dropna().isin(YES | NO | UNKNOWN).mean()
        if ratio > 0.5:
            df[col] = df[col].apply(normalize)
    return df

# 4) CLEAN NUMERICAL VALUES
def clean_numeric(df):
    df = df.copy()
    if "age" in df.columns:
        df["age"] = pd.to_numeric(df["age"], errors="coerce")
        df.loc[
            (df["age"] < 10) | (df["age"] > 100),
            "age"
        ] = pd.NA
    return df

# 5) REMOVE UNUSED COLUMNS
def drop_unused_columns(df):
    drop_cols = {
        "timestamp",
        "comments",
        "why_or_why_not"
    }
    return df.drop(
        columns=[c for c in drop_cols if c in df.columns]
    )

# 6) COMPLETE CLEANING PIPELINE
def clean_data(df):
    df = normalize_text(df)
    df = normalize_binary_values(df)
    df = clean_numeric(df)
    df = drop_unused_columns(df)
    return df