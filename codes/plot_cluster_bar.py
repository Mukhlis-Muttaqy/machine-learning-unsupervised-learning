# IU International University Machine Learning Case Study
# Goal:
# Visualize cluster distributions


import pandas as pd
import matplotlib.pyplot as plt

# 1) PLOT CLUSTER DISTRIBUTION
def plot_cluster_distribution(df, column):
    (
        df.groupby("cluster")[column]
        .value_counts(normalize=True)
        .unstack()
        .plot(kind="bar", stacked=True)
    )
    plt.title(f"Distribution of '{column}' per Cluster")
    plt.ylabel("Ratio")
    plt.show()



