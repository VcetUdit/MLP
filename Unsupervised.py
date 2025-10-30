# Step 0: Import required libraries
# pandas -> for data manipulation
# matplotlib -> for plotting visualizations
# sklearn.preprocessing.StandardScaler -> to normalize numerical features
# sklearn.cluster.KMeans -> to perform K-Means clustering
# sklearn.decomposition.PCA -> to reduce dimensionality for visualization
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Step 1: Load the dataset
# Load the Wholesale Customers dataset from a local CSV file
data = pd.read_csv("C:/Users/UDIT/Downloads/WholesaleCustomers.csv")  # Ensure the file is in the working directory

# Step 2: Drop categorical columns 'Channel' and 'Region'
# K-Means works on numerical features, so categorical features are removed
data_num = data.drop(['Channel', 'Region'], axis=1)

# Step 3: Scale numerical features
# StandardScaler standardizes features by removing the mean and scaling to unit variance
# This ensures all features contribute equally to the distance calculation in K-Means
scaler = StandardScaler()
data_scaled = scaler.fit_transform(data_num)

# Step 4: Apply K-Means with fixed K=3
# Initialize KMeans with 3 clusters and random_state for reproducibility
# n_init='auto' lets sklearn choose the number of initializations automatically
optimal_k = 3
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')
clusters = kmeans.fit_predict(data_scaled)  # Fit the model and predict cluster labels for each data point

# Step 5: Add cluster labels to the original dataset
# This allows us to analyze which customers belong to which cluster
data['Cluster'] = clusters

# Step 6: Reduce dimensions to 2D using PCA for visualization
# PCA transforms high-dimensional data into 2 principal components
# This helps visualize clusters in a 2D scatter plot
pca = PCA(n_components=2)
data_pca = pca.fit_transform(data_scaled)

# Step 7: Plot clusters
plt.figure(figsize=(10, 7))
# Scatter plot with color coding based on cluster labels
scatter = plt.scatter(data_pca[:, 0], data_pca[:, 1], c=clusters, cmap='viridis', s=50)

# Create a legend showing cluster numbers
handles, _ = scatter.legend_elements()
labels = [f"Cluster {i}" for i in range(optimal_k)]
plt.legend(handles, labels, title="Clusters")

# Label axes and add title
plt.xlabel('Principal Component 1')
plt.ylabel('Principal Component 2')
plt.title('Customer Segments - PCA Visualization with K-Means Clusters')
plt.grid(True)
plt.show()

# Step 8: Display number of data points in each cluster
# This helps understand the size of each customer segment
print("\nNumber of data points in each cluster:")
print(data['Cluster'].value_counts())