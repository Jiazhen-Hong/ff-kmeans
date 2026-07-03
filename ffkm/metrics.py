import numpy as np


def centroid_index(reference_centers, cluster_centers):
    reference_centers = np.asarray(reference_centers, dtype=float)
    cluster_centers = np.asarray(cluster_centers, dtype=float)
    if len(reference_centers) == 0 or len(cluster_centers) == 0:
        raise ValueError("centers must be non-empty")

    mapped_reference = []
    duplicate_reference = 0
    for center in cluster_centers:
        index = int(np.argmin(((reference_centers - center) ** 2).sum(axis=1)))
        if index in mapped_reference:
            duplicate_reference += 1
        else:
            mapped_reference.append(index)

    mapped_clusters = []
    duplicate_clusters = 0
    for center in reference_centers:
        index = int(np.argmin(((cluster_centers - center) ** 2).sum(axis=1)))
        if index in mapped_clusters:
            duplicate_clusters += 1
        else:
            mapped_clusters.append(index)

    return max(duplicate_reference, duplicate_clusters)
