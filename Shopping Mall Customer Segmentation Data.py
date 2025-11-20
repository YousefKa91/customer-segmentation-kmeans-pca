# Customer Segmentation - K-Means Clustering with PCA

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')
import os

from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)
from scipy.stats import zscore
from collections import Counter

# Plot settings
sns.set_style("whitegrid")
plt.rcParams['figure.dpi'] = 100

# Set working directory
os.chdir(os.path.dirname(os.path.abspath(__file__)))

# Load dataset
try:
    df = pd.read_csv('Shopping Mall Customer Segmentation Data.csv')
except FileNotFoundError:
    print("Error: 'Shopping Mall Customer Segmentation Data.csv' not found.")
    raise SystemExit

print("Dataset Overview:")
print(df.head())
print("\nDataset Shape:", df.shape)
print("\nDataset Info:")
print(df.info())
print("\nMissing Values:", df.isnull().sum().sum())

# --- Feature Engineering ---

# Convert income to thousands for readability
df['Annual Income (k$)'] = df['Annual Income'] / 1000.0

# Select clustering features
feature_columns = ['Age', 'Annual Income (k$)', 'Spending Score']
X = df[feature_columns].copy()

# Handle missing values if any
X.fillna(X.median(), inplace=True)

# Remove outliers (keep |z| < 3)
z_scores = np.abs(zscore(X))
outlier_mask = (z_scores < 3).all(axis=1)
X = X[outlier_mask]
print(f"\nData after outlier removal: {X.shape[0]} samples")

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
X_scaled = pd.DataFrame(X_scaled, columns=feature_columns, index=X.index)

# --- PCA for Clustering ---

# Use 2 principal components for clustering
pca_clustering = PCA(n_components=2, random_state=42)
X_pca = pca_clustering.fit_transform(X_scaled)
X_pca = pd.DataFrame(X_pca, columns=['PC1', 'PC2'], index=X.index)

variance_explained = pca_clustering.explained_variance_ratio_
cumulative_variance = np.sum(variance_explained)

print("\n=== PCA for Clustering ===")
print(f"PC1 variance: {variance_explained[0]*100:.2f}%")
print(f"PC2 variance: {variance_explained[1]*100:.2f}%")
print(f"Cumulative: {cumulative_variance*100:.2f}%")
print("Clustering performed in 2D PCA space.\n")

# --- Find Optimal K ---

print("Finding optimal number of clusters...")
k_range = range(2, 11)
wcss_values = []
silhouette_values = []
db_values = []
ch_values = []

for k in k_range:
    model = KMeans(
        n_clusters=k,
        init='k-means++',
        n_init=15,
        random_state=42
    )
    labels_k = model.fit_predict(X_pca)
    
    wcss_values.append(model.inertia_)
    silhouette_values.append(silhouette_score(X_pca, labels_k))
    db_values.append(davies_bouldin_score(X_pca, labels_k))
    ch_values.append(calinski_harabasz_score(X_pca, labels_k))

best_silhouette_k = list(k_range)[np.argmax(silhouette_values)]
best_db_k = list(k_range)[np.argmin(db_values)]
best_ch_k = list(k_range)[np.argmax(ch_values)]

print("\nOptimal K recommendations:")
print(f"  Silhouette Score:        K = {best_silhouette_k} (score: {max(silhouette_values):.4f})")
print(f"  Davies-Bouldin Index:    K = {best_db_k} (score: {min(db_values):.4f})")
print(f"  Calinski-Harabasz Score: K = {best_ch_k} (score: {max(ch_values):.2f})")

# Select K by majority vote
votes = [best_silhouette_k, best_db_k, best_ch_k]
optimal_k = Counter(votes).most_common(1)[0][0]
print(f"\nFinal recommendation: K = {optimal_k}")

# --- Validation Metrics Plot ---

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle('Cluster Validation Metrics (PCA-based)', fontsize=16, fontweight='bold')

axes[0, 0].plot(k_range, wcss_values, 'o-', linewidth=2,
                markersize=8, color='steelblue')
axes[0, 0].set_title('Within-Cluster Sum of Squares', fontweight='bold')
axes[0, 0].set_xlabel('Number of Clusters (K)')
axes[0, 0].set_ylabel('WCSS')
axes[0, 0].grid(True, alpha=0.3)

axes[0, 1].plot(k_range, silhouette_values, 'o-', linewidth=2,
                markersize=8, color='steelblue')
axes[0, 1].axvline(best_silhouette_k, color='red',
                   linestyle='--', alpha=0.7)
axes[0, 1].set_title('Silhouette Score', fontweight='bold')
axes[0, 1].set_xlabel('Number of Clusters (K)')
axes[0, 1].set_ylabel('Score')
axes[0, 1].grid(True, alpha=0.3)

axes[1, 0].plot(k_range, db_values, 'o-', linewidth=2,
                markersize=8, color='steelblue')
axes[1, 0].axvline(best_db_k, color='red',
                   linestyle='--', alpha=0.7)
axes[1, 0].set_title('Davies-Bouldin Index', fontweight='bold')
axes[1, 0].set_xlabel('Number of Clusters (K)')
axes[1, 0].set_ylabel('Index')
axes[1, 0].grid(True, alpha=0.3)

axes[1, 1].plot(k_range, ch_values, 'o-', linewidth=2,
                markersize=8, color='steelblue')
axes[1, 1].axvline(best_ch_k, color='red',
                   linestyle='--', alpha=0.7)
axes[1, 1].set_title('Calinski-Harabasz Score', fontweight='bold')
axes[1, 1].set_xlabel('Number of Clusters (K)')
axes[1, 1].set_ylabel('Score')
axes[1, 1].grid(True, alpha=0.3)

plt.tight_layout()
plt.show()

# --- Train Final Model ---

print(f"\nTraining K-Means with K={optimal_k}...")
final_model = KMeans(
    n_clusters=optimal_k,
    init='k-means++',
    n_init=25,
    max_iter=400,
    random_state=42
)
labels = final_model.fit_predict(X_pca)
centroids_pca = final_model.cluster_centers_

final_silhouette = silhouette_score(X_pca, labels)
final_db = davies_bouldin_score(X_pca, labels)
final_ch = calinski_harabasz_score(X_pca, labels)

print("\nFinal model performance:")
print(f"  Silhouette Score:        {final_silhouette:.4f}")
print(f"  Davies-Bouldin Index:    {final_db:.4f}")
print(f"  Calinski-Harabasz Score: {final_ch:.2f}")

# Cluster distribution
unique, counts = np.unique(labels, return_counts=True)
print("\nCluster distribution:")
for cluster_id, count in zip(unique, counts):
    percentage = (count / len(labels)) * 100
    print(f"  Cluster {cluster_id}: {count} samples ({percentage:.1f}%)")

# Attach labels
X['Cluster'] = labels
X_scaled['Cluster'] = labels
X_pca['Cluster'] = labels

# --- Segment Profiles ---

print("\nSegment profiles:")
for cluster_id in sorted(unique):
    cluster_data = X[X['Cluster'] == cluster_id]
    print(f"\nCluster {cluster_id}:")
    print(f"  Size: {len(cluster_data)} customers")
    for feature in feature_columns:
        mean_val = cluster_data[feature].mean()
        overall_mean = X[feature].mean()
        deviation = ((mean_val - overall_mean) / overall_mean) * 100
        print(f"  {feature}: {mean_val:.2f} ({deviation:+.1f}% vs overall)")

# --- Visualization: PCA Space ---

plt.figure(figsize=(12, 8))
colors = plt.cm.tab10(np.linspace(0, 1, optimal_k))

for cluster_id in unique:
    mask = labels == cluster_id
    plt.scatter(
        X_pca.loc[mask, 'PC1'],
        X_pca.loc[mask, 'PC2'],
        c=[colors[cluster_id]],
        label=f'Cluster {cluster_id}',
        s=100, alpha=0.6,
        edgecolors='white', linewidth=1
    )

plt.scatter(
    centroids_pca[:, 0], centroids_pca[:, 1],
    c='black', marker='X',
    s=400, edgecolors='white',
    linewidth=2, label='Centroids'
)
plt.xlabel(f'PC1 ({variance_explained[0]*100:.1f}% variance)',
           fontsize=12, fontweight='bold')
plt.ylabel(f'PC2 ({variance_explained[1]*100:.1f}% variance)',
           fontsize=12, fontweight='bold')
plt.title('Customer Segments in PCA Space', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Visualization: Original Feature Space ---

plt.figure(figsize=(12, 8))

for cluster_id in unique:
    mask = labels == cluster_id
    plt.scatter(
        X_scaled.loc[mask, 'Annual Income (k$)'],
        X_scaled.loc[mask, 'Spending Score'],
        c=[colors[cluster_id]],
        label=f'Cluster {cluster_id}',
        s=100, alpha=0.6,
        edgecolors='white', linewidth=1
    )

plt.xlabel('Annual Income (k$) [standardized]', fontsize=12, fontweight='bold')
plt.ylabel('Spending Score [standardized]', fontsize=12, fontweight='bold')
plt.title('Customer Segments in Original Feature Space', fontsize=14, fontweight='bold')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Segment Comparison Heatmap ---

segment_means = []
for cluster_id in unique:
    cluster_data = X[X['Cluster'] == cluster_id]
    means = [cluster_data[feature].mean() for feature in feature_columns]
    segment_means.append(means)

plt.figure(figsize=(10, 8))
sns.heatmap(
    np.array(segment_means).T,
    annot=True, fmt='.2f', cmap='YlOrRd',
    xticklabels=[f'Cluster {i}' for i in unique],
    yticklabels=feature_columns,
    linewidths=0.5
)
plt.title('Segment Comparison Heatmap', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- PCA Component Loadings ---

print("\n=== PCA component loadings ===")
print("Contribution of each feature to principal components:\n")

loadings = pd.DataFrame(
    pca_clustering.components_.T,
    columns=['PC1', 'PC2'],
    index=feature_columns
)
print(loadings)

plt.figure(figsize=(10, 6))
sns.heatmap(
    loadings, annot=True, fmt='.3f', cmap='RdBu_r',
    center=0, linewidths=1, cbar_kws={'label': 'Loading'}
)
plt.title('PCA Component Loadings', fontsize=14, fontweight='bold')
plt.xlabel('Principal Components')
plt.ylabel('Original Features')
plt.tight_layout()
plt.show()

# --- Save Results ---

output_df = df.loc[X.index].copy()
output_df['Cluster'] = labels
output_df['PC1'] = X_pca['PC1'].values
output_df['PC2'] = X_pca['PC2'].values
output_df.to_csv('customer_segmentation_results_pca.csv', index=False)

print("\n=== Results saved to 'customer_segmentation_results_pca.csv' ===")
print("\n=== Analysis complete ===")
