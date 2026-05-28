# IU International University Machine Learning Case Study
# Goal:
# Create a 2D visualization of the reduced dataset


import matplotlib.pyplot as plt

# 1) PLOT 2D DATA
def plot_2d(X_2d):
    plt.scatter(
        X_2d[:, 0],
        X_2d[:, 1],
        alpha=0.5
    )
    plt.title("2D Projection (SVD)")
    plt.show()



