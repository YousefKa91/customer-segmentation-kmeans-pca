# Customer Segmentation - K-Means Clustering

This project analyzes customer segmentation using K-Means clustering with PCA-based dimensionality reduction. The analysis includes exploratory data analysis (EDA), optimal cluster determination, model building, and visualization of customer segments.

## Project Structure

customer-segmentation-kmeans/
├── Shopping Mall Customer Segmentation Data.csv # Dataset
├── Shopping Mall Customer Segmentation Data.py # Main script (run this)
├── customer_segmentation_results_pca.csv # Generated output
└── README.md # This file


## Data

Raw Data: The raw dataset (Shopping Mall Customer Segmentation Data.csv) should be located in the same folder as the Python code. It contains customer information including Customer ID, age, gender, annual income, and spending score. Spending score is a composite metric determined by analyzing customer behavior and purchasing patterns. Please note that this is an educational example, and real-world scenarios require additional considerations such as temporal dynamics and market-specific factors.

## Install dependencies

Python 3.x
- pandas — Data manipulation
- numpy — Numerical computing
- scikit-learn — Machine learning (KMeans, PCA, StandardScaler)
- matplotlib — Visualization
- seaborn — Statistical visualization
- scipy — Statistical computations

## Run the main script

python "Shopping Mall Customer Segmentation Data.py"


## Actual Results from a Recent Run

See Figures 1 to 5

**Model:** K-Means clustering (K=7) performed in 2D PCA space. PCA reduces the original 3 features to 2 principal components capturing 67.04% of variance.

**Performance metrics:**
- Silhouette Score: 0.3540
- Davies-Bouldin Index: 0.8021 (lower is better)
- Calinski-Harabasz Score: 11729.85

**Cluster distribution:**
- Cluster 0: 2,078 customers (13.8%) — **High earners, older, high spenders**
- Cluster 1: 2,013 customers (13.3%) — **Young professionals, high income, very high spenders**
- Cluster 2: 1,982 customers (13.1%) — **Young, low-mid income, high spenders**
- Cluster 3: 2,057 customers (13.6%) — **Middle-aged, low income, low spenders**
- Cluster 4: 2,949 customers (19.6%) — **Average across all dimensions**
- Cluster 5: 1,988 customers (13.2%) — **Seniors, low income, very low spenders**
- Cluster 6: 2,012 customers (13.3%) — **Wealthy seniors, low spenders**

**Generated figures:**
- Figure 1: Cluster validation metrics (WCSS, Silhouette, Davies-Bouldin, Calinski-Harabasz)
- Figure 2: Customer segments in PCA space with centroids
- Figure 3: Customer segments in original feature space (standardized)
- Figure 4: Segment comparison heatmap (average values by cluster)
- Figure 5: PCA component loadings

**Plain-Language Explanation for Non-Experts:**

The analysis identified 7 distinct customer groups based on age, income, and spending behavior:

- **PC1 (33.6% variance):** Primarily captures age differences — older customers on the right, younger on the left
- **PC2 (33.4% variance):** Primarily captures income and spending — high earners and spenders at the top

**Key insights:**
- **Target marketing:** Clusters 0, 1, and 2 are high-value segments (high spending scores) worth prioritizing
- **Age matters:** Older customers split into two groups — wealthy low-spenders (Cluster 6) and high-spenders (Cluster 0)
- **Income ≠ Spending:** High income doesn't always mean high spending (e.g., Cluster 6)

**Example:** A customer aged 35 with $150k income and spending score of 80 would likely belong to Cluster 1 (young professionals with high spending), making them ideal for premium product campaigns.

## Important Considerations

This is an unsupervised learning model using K-Means clustering, so please consider:
- Different distance metrics (e.g., cosine similarity, Manhattan distance)
- Alternative clustering algorithms (DBSCAN, hierarchical clustering, Gaussian Mixture Models)
- Feature engineering (e.g., income-to-spending ratio, age groups)
- Temporal analysis (how segments evolve over time)
- External validation with business outcomes (conversion rates, lifetime value)

## License

This project is licensed under the **MIT License**.

You are FREE to:
- ✅ Use for personal or commercial projects
- ✅ Modify and adapt the code
- ✅ Share or redistribute

Just keep the original copyright notice.

---

## Acknowledgments

- Dataset: [Zubair Mustafa](https://www.kaggle.com/datasets/zubairmustafa/shopping-mall-customer-segmentation-data) on Kaggle