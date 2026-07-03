import numpy as np
from sklearn.datasets import make_blobs

from ffkm import FFKMeans, centroid_index


def test_ffkm_fit_predict_shapes():
    X, _ = make_blobs(n_samples=300, centers=4, random_state=0)
    model = FFKMeans(n_clusters=4, random_state=0, min_cluster_size=1)
    labels = model.fit_predict(X)
    assert labels.shape == (300,)
    assert model.cluster_centers_.shape == (4, 2)
    assert np.isfinite(model.inertia_)


def test_ffkm_all_detection_pairs_run():
    X, _ = make_blobs(n_samples=300, centers=4, cluster_std=0.8, random_state=1)
    for ofm_method in ["SD", "TD", "RD"]:
        for mfo_method in ["PD", "OI"]:
            model = FFKMeans(
                n_clusters=4,
                random_state=0,
                ofm_method=ofm_method,
                mfo_method=mfo_method,
                min_cluster_size=1,
            ).fit(X)
            assert model.cluster_centers_.shape == (4, 2)
            assert np.isfinite(model.inertia_)


def test_centroid_index_zero_for_permuted_centers():
    gt = np.array([[0, 0], [1, 1], [2, 2]])
    centers = np.array([[2, 2], [0, 0], [1, 1]])
    assert centroid_index(gt, centers) == 0
