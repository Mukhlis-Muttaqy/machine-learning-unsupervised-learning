# IU International University Machine Learning Case Study
# Goal:
# Run the complete clustering pipeline


from daten_ablesen import load_data, basic_eda
from daten_bereinigen import clean_data
from features_hinzufügen import build_preprocessor
from daten_reduzieren import reduce_dimensions
from clustern import evaluate_k, cluster_data
from plot_silhouette_scores import plot_silhouette
from plot_2d_darstellung import plot_2d
from plot_clusters_2d import plot_clusters
from plot_cluster_bar import plot_cluster_distribution
from config import CLUSTER_RANGE, FINAL_K


# 1) RUN COMPLETE PIPELINE
def main():
    # Load dataset
    df = load_data()
    basic_eda(df)
    # Clean data
    df_clean = clean_data(df)
    # Feature engineering
    preprocessor = build_preprocessor(df_clean)
    X = preprocessor.fit_transform(df_clean)
    # Reduce dimensions
    X_reduced, _ = reduce_dimensions(X)
    # Plot 2D projection
    plot_2d(X_reduced[:, :2])
    # Evaluate clusters
    scores = evaluate_k(X_reduced, CLUSTER_RANGE)
    plot_silhouette(scores)
    # Final clustering
    labels, _ = cluster_data(X_reduced, FINAL_K)
    df_clean["cluster"] = labels
    # Plot clusters
    plot_clusters(X_reduced[:, :2], labels)
    # Plot cluster distribution
    plot_cluster_distribution(
        df_clean,
        column="Do you have a family history of mental illness?"
    )

if __name__ == "__main__":
    main()
