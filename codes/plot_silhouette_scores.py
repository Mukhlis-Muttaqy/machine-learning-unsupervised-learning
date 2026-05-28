# IU International University Machine Learning Case Study
# Goal:
# Plot silhouette scores for different cluster numbers


import matplotlib.pyplot as plt

# 1) PLOT SILHOUETTE SCORES
def plot_silhouette(scores):
    plt.plot(
        list(scores.keys()),
        list(scores.values()),
        marker="o"
    )
    plt.xlabel("k")
    plt.ylabel("Silhouette Score")
    plt.title("Silhouette Analysis")
    plt.show()



