# IU International University Machine Learning Case Study
# Goal:
# Visualize clusters in 2D


import matplotlib.pyplot as plt

# 1) PLOT CLUSTERS
def plot_clusters(X_2d, labels):
    plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        c=labels,
        cmap="tab10"
    )
    plt.title("Cluster Projection (2D)")
    plt.show()



