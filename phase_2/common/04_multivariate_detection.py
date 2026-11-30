import numpy as np
from sklearn.cluster import KMeans
from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors
from sklearn.preprocessing import StandardScaler


def standardize(values):
    return StandardScaler().fit_transform(values)


def knn_distance(values, neighbors=5):
    return NearestNeighbors(n_neighbors=neighbors).fit(values).kneighbors()[0][:, -1]


def lof_score(values, neighbors=10):
    model = LocalOutlierFactor(n_neighbors=neighbors).fit(values)
    return -model.negative_outlier_factor_


def kmeans_distance(values, clusters=3):
    model = KMeans(n_clusters=clusters, n_init=10, random_state=42).fit(values)
    return model.transform(values).min(axis=1)


def covariance_condition(values):
    return float(np.linalg.cond(np.atleast_2d(np.cov(values, rowvar=False))))


def mahalanobis_distance(values, max_condition=1e6):
    centered = values - values.mean(axis=0)
    covariance = np.atleast_2d(np.cov(values, rowvar=False))
    condition = np.linalg.cond(covariance)
    if not np.isfinite(condition) or condition >= max_condition:
        raise ValueError("Mahalanobis requires a well-conditioned covariance matrix")
    solved = np.linalg.solve(covariance, centered.T)
    return np.sqrt(np.maximum(0, np.einsum("ij,ji->i", centered, solved)))
