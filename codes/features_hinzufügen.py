# IU International University Machine Learning Case Study
# Goal:
# Prepare numerical and categorical data for clustering

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer

# 1) BUILD PREPROCESSOR
def build_preprocessor(df):
    # Select numerical columns
    num_cols = df.select_dtypes(
        include=["int64", "float64"]
    ).columns
    # Select categorical columns
    cat_cols = df.select_dtypes(
        include="object"
    ).columns
    # Numerical pipeline
    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])
    # Categorical pipeline
    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(
                strategy="constant",
                fill_value="unknown"
            )
        ),
        (
            "onehot",
            OneHotEncoder(handle_unknown="ignore")
        )
    ])
    # Combine both pipelines
    preprocessor = ColumnTransformer([
        ("num", numeric_pipeline, num_cols),
        ("cat", categorical_pipeline, cat_cols),
    ])
    return preprocessor