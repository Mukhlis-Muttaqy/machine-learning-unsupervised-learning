# Case Study – Mental Health Analysis in Technology-Related Professions

This project was created as part of the module **Machine Learning – Unsupervised Learning and Feature Engineering** at IU International University.

The goal of this project was to analyze survey data related to mental health in technology-related professions using unsupervised learning methods. The analysis focused on identifying similar response patterns and possible behavioral or stress-related groups within the dataset.

During the project, several machine learning and preprocessing methods were used, including data cleaning, One-Hot Encoding, scaling of numerical values, dimensionality reduction with Truncated SVD, clustering with K-Means, and different visualizations for the interpretation of the results.

The project was conducted using the dataset *Mental Health in Tech Survey 2016*. The dataset contains responses from 1,433 participants working in technology-related professions and includes 63 features related to working conditions, mental health, and workplace support.

Dataset source:  
https://www.kaggle.com/osmi/mental-health-in-tech-2016

The categorical data was transformed into numerical representations using One-Hot Encoding. Numerical values were scaled before clustering. To reduce the high dimensionality caused by the encoding process, Truncated Singular Value Decomposition (Truncated SVD) was applied. The K-Means algorithm together with silhouette score evaluation was used to determine a suitable number of clusters.

Several visualizations were created during the analysis, including 2D cluster projections, silhouette score plots, cluster distribution plots, and bar charts for selected response distributions. These visualizations helped to better understand the resulting groups and patterns within the dataset.

To run the project, first install the required packages:

```bash
pip install -r requirements.txt
```

After that, start the project with:

```bash
python codes/main.py
```

After starting the program, enter the path to the dataset file when prompted.


The Python source files are located inside the `codes` folder. The repository also contains the dataset file, the requirements file, the README, and the `.gitignore` configuration.