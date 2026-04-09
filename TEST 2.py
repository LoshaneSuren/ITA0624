import numpy as np
from sklearn.mixture import GaussianMixture

# Input data
X = np.array([[1], [2], [3], [8], [9], [10]])

# Create EM model (Gaussian Mixture Model)
em = GaussianMixture(n_components=2, random_state=0)

# Fit the model
em.fit(X)

# Predict cluster for each data point
labels = em.predict(X)

# Output
print("Data Points:", X.ravel())
print("Cluster Labels:", labels)
print("Means:", em.means_.ravel())
