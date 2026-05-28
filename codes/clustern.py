# IU International University Machine Learning Case Study
# Goal:
# Load the dataset and perform basic exploratory data analysis

import pandas as pd

# 1) LOAD DATASET
def load_data():
    dataset_path = input("Dataset path: ").strip().strip('"')
    df = pd.read_csv(dataset_path)
    return df

# 2) BASIC EXPLORATORY DATA ANALYSIS
def basic_eda(df):
    df.info()
    return {
        "shape": df.shape,
        "head": df.head(3),
        "missing_ratio": df.isna().mean().sort_values(ascending=False),
    }
