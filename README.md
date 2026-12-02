# Netflix Engagement Analysis Using Unsupervised Learning

Final project — Introduction to Machine Learning, Keiser University.

## Overview

This project explores patterns in Netflix content engagement using K-Means and Agglomerative Hierarchical Clustering (Ward linkage). The goal is to segment titles by viewing hours and global availability without predefined labels.

## Dataset

The project uses `Netflix Engagement (plus).csv`, supplied for the course. It contains 18,332 records and nine columns. After cleaning, 18,214 records remain. The CSV is not included in this repository; obtain the course dataset before running the notebook.

## Methodology

1. Explore missing values, duplicates and viewing-hour distributions.
2. Clean records and select viewing hours and global availability as features.
3. Apply `log1p` and RobustScaler to viewing hours; encode availability as 0 or 1.
4. Compare both clustering algorithms on the same reproducible sample of 5,000 records (random seed 42), testing K = 2–10.
5. Examine the elbow plot, dendrogram, internal metrics, cluster sizes and profiles.
6. Fit the selected K-Means model with K = 10 on all cleaned records.

## Model comparison

Recorded experimental results on the common sample:

| Model | K | Silhouette ↑ | Davies-Bouldin ↓ | Calinski-Harabasz ↑ | Fit time (s) |
|---|---:|---:|---:|---:|---:|
| K-Means | 4 | 0.5949 | 0.5614 | 7664.66 | 0.1004 |
| K-Means | 10 | 0.6458 | 0.4961 | 18147.66 | 0.0572 |
| Hierarchical | 4 | 0.5850 | 0.5728 | 7246.01 | 1.0545 |
| Hierarchical | 9 | 0.6231 | 0.5032 | 16292.23 | 0.7205 |

K-Means with K = 10 achieved the strongest overall internal metrics among these configurations. K = 4 remains a simpler alternative for interpretation. Fit times are individual measurements and may vary across runs.

## Final results

| Metric | Value |
|---|---:|
| Records | 18,214 |
| Clusters | 10 |
| Silhouette (5,000-record sample) | 0.6311 |
| Davies-Bouldin | 0.4958 |
| Calinski-Harabasz | 69042.3233 |

The final model identifies four globally available and six non-globally available clusters. The highest-engagement global cluster averages approximately 51.25 million viewing hours per title, while the highest-engagement non-global cluster averages 32.23 million.

## How to run

1. Open [Google Colab](https://colab.research.google.com/).
2. Select File > Upload notebook and choose `Netflix_Engagement_ML.ipynb` from this repository.
3. Run the notebook from top to bottom. Upload the course CSV when prompted.
4. Review the evaluation tables, plots and final cluster profiles.

The notebook uses Python, NumPy, pandas, Matplotlib, seaborn, SciPy and scikit-learn, available in the standard Colab environment.

## Repository contents

- `Netflix_Engagement_ML.ipynb` — complete analysis, model comparison and final results.
- `README.md` — project overview and execution instructions.

## Limitations

The model uses only two features. Global availability strongly influences the partition, and viewing hours do not directly measure satisfaction, profitability or future demand. Internal clustering metrics are not classification accuracy, and the analysis does not establish causal relationships. Cluster identifiers are arbitrary and displayed starting at 1.

## References

- [scikit-learn: Clustering](https://scikit-learn.org/stable/modules/clustering.html)
- [scikit-learn: RobustScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.RobustScaler.html)
- [SciPy: Hierarchical clustering](https://docs.scipy.org/doc/scipy/reference/cluster.hierarchy.html)
