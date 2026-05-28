# IU International University Machine Learning Case Study
# Goal:
# Perform clustering and evaluate cluster quality

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from config import RANDOM_STATE


# 1) EVALUATE CLUSTER NUMBERS
def evaluate_k(X, k_range):
    scores = {}
    for k in k_range:
        model = KMeans(
            n_clusters=k,
            random_state=RANDOM_STATE
        )
        labels = model.fit_predict(X)
        scores[k] = silhouette_score(X, labels)
        return scores


# 2) CREATE FINAL CLUSTERS
def cluster_data(X, k):
    model = KMeans(
        n_clusters=k,
        random_state=RANDOM_STATE
    )
    labels = model.fit_predict(X)
    return labels, model



