# IU International University Machine Learning Case Study
# Goal:
# Reduce the dimensionality of the dataset using Truncated SVD


from sklearn.decomposition import TruncatedSVD
from config import RANDOM_STATE

# 1) DIMENSION REDUCTION
def reduce_dimensions(X, n_components=50):

    # Get number of features
    n_features = X.shape[1]
    # Prevent invalid component size
    n_components = min(n_components, n_features - 1)
    # Create SVD model
    svd = TruncatedSVD(
        n_components=n_components,
        random_state=RANDOM_STATE
    )
    # Reduce dimensions
    X_reduced = svd.fit_transform(X)
    return X_reduced, svd