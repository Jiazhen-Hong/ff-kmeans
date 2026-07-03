import numpy as np
from sklearn.base import BaseEstimator, ClusterMixin
from sklearn.cluster import KMeans
from sklearn.utils.validation import check_array, check_is_fitted


class FFKMeans(BaseEstimator, ClusterMixin):
    def __init__(
        self,
        n_clusters=8,
        max_iter=30,
        random_state=None,
        ofm_method="SD",
        mfo_method="PD",
        lloyd_max_iter=3,
        min_cluster_size=10,
        radius_scale=0.1,
        n_init_retry=100,
    ):
        self.n_clusters = n_clusters
        self.max_iter = max_iter
        self.random_state = random_state
        self.ofm_method = ofm_method
        self.mfo_method = mfo_method
        self.lloyd_max_iter = lloyd_max_iter
        self.min_cluster_size = min_cluster_size
        self.radius_scale = radius_scale
        self.n_init_retry = n_init_retry

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64)
        centers, labels, inertia = self._initial_lloyd(X, self.n_clusters)
        self.history_ = {
            "inertia": [float(inertia)],
            "centers": [centers.copy()],
            "labels": [labels.copy()],
            "ofm": [],
            "mfo": [],
            "intermediate_centers": [centers.copy()],
        }

        for _ in range(self.max_iter):
            ofm = self._detect_ofm(X, centers, labels)
            split_centers = self._fission(X, centers, labels, ofm)
            if len(split_centers) != len(centers) + 1:
                break
            split_labels = _nearest_labels(X, split_centers)
            mfo = self._detect_mfo(X, split_centers, split_labels)
            merged_centers = self._fusion(split_centers, mfo)
            new_centers, new_labels, new_inertia = self._lloyd_from_centers(X, merged_centers)

            self.history_["ofm"].append(int(ofm))
            self.history_["mfo"].append((int(mfo[0]), int(mfo[1])))
            self.history_["intermediate_centers"].append(split_centers.copy())
            self.history_["intermediate_centers"].append(merged_centers.copy())

            if new_inertia >= self.history_["inertia"][-1]:
                break

            centers = new_centers
            labels = new_labels
            self.history_["inertia"].append(float(new_inertia))
            self.history_["centers"].append(centers.copy())
            self.history_["labels"].append(labels.copy())
            self.history_["intermediate_centers"].append(centers.copy())

        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = self.history_["inertia"][-1]
        self.n_iter_ = len(self.history_["inertia"]) - 1
        return self

    def predict(self, X):
        check_is_fitted(self, "cluster_centers_")
        X = check_array(X, dtype=np.float64)
        return _nearest_labels(X, self.cluster_centers_)

    def fit_predict(self, X, y=None):
        return self.fit(X).labels_

    def _initial_lloyd(self, X, n_clusters):
        seed = 0 if self.random_state is None else int(self.random_state)
        best = None
        for offset in range(max(1, self.n_init_retry)):
            model = KMeans(
                n_clusters=n_clusters,
                init="random",
                n_init=1,
                random_state=seed + offset,
                algorithm="lloyd",
            ).fit(X)
            counts = np.bincount(model.labels_, minlength=n_clusters)
            best = model
            if counts.min() >= self.min_cluster_size:
                break
        return best.cluster_centers_, best.labels_, best.inertia_

    def _lloyd_from_centers(self, X, centers):
        model = KMeans(
            n_clusters=len(centers),
            init=centers,
            n_init=1,
            max_iter=self.lloyd_max_iter,
            algorithm="lloyd",
        ).fit(X)
        return model.cluster_centers_, model.labels_, model.inertia_

    def _fission(self, X, centers, labels, index):
        points = X[labels == index]
        if len(points) < 2:
            return centers.copy()
        split = KMeans(
            n_clusters=2,
            init="random",
            n_init=1,
            random_state=0,
            algorithm="lloyd",
        ).fit(points).cluster_centers_
        return np.vstack((np.delete(centers, index, axis=0), split))

    def _fusion(self, centers, pair):
        pair = np.asarray(pair, dtype=int)
        merged = centers[pair].mean(axis=0)
        return np.vstack((np.delete(centers, pair, axis=0), merged))

    def _detect_ofm(self, X, centers, labels):
        method = self.ofm_method.upper()
        if method == "SD":
            scores = [_mean_squared_distance(X[labels == i], c) for i, c in enumerate(centers)]
            return int(np.argmax(scores))
        if method == "TD":
            scores = [_sum_squared_distance(X[labels == i], c) for i, c in enumerate(centers)]
            return int(np.argmax(scores))
        if method == "RD":
            return self._detect_ofm_radius(X, centers, labels)
        raise ValueError("ofm_method must be one of {'SD', 'TD', 'RD'}")

    def _detect_ofm_radius(self, X, centers, labels):
        median_dist = []
        for i, center in enumerate(centers):
            points = X[labels == i]
            median_dist.append(np.sqrt(_median_squared_distance(points, center)))
        radius = self.radius_scale * np.min(median_dist)
        while True:
            counts = []
            sizes = []
            for i, center in enumerate(centers):
                points = X[labels == i]
                counts.append(np.sum(_squared_distances(points, center) <= radius * radius))
                sizes.append(max(len(points), 1))
            if max(counts) > 10 or radius == 0:
                break
            radius *= 2
        return int(np.argmin(np.asarray(counts) / np.asarray(sizes)))

    def _detect_mfo(self, X, centers, labels):
        method = self.mfo_method.upper()
        if method == "PD":
            return _closest_center_pair(centers)
        if method == "OI":
            return self._detect_mfo_objective_increment(X, centers, labels)
        raise ValueError("mfo_method must be one of {'PD', 'OI'}")

    def _detect_mfo_objective_increment(self, X, centers, labels):
        current = _inertia(X, centers)
        increments = []
        for i, center in enumerate(centers):
            reduced = np.delete(centers, i, axis=0)
            increments.append(_inertia(X, reduced) - current)
        i = int(np.argmin(increments))
        candidates = [j for j in range(len(centers)) if j != i]
        distances = np.linalg.norm(centers[candidates] - centers[i], axis=1)
        j = candidates[int(np.argmin(distances))]
        return i, j


class FissionOnlyKMeans(FFKMeans):
    def __init__(
        self,
        n_clusters=8,
        target_clusters=None,
        max_iter=30,
        random_state=None,
        ofm_method="SD",
        lloyd_max_iter=3,
        min_cluster_size=10,
        radius_scale=0.1,
        n_init_retry=100,
    ):
        super().__init__(
            n_clusters=n_clusters,
            max_iter=max_iter,
            random_state=random_state,
            ofm_method=ofm_method,
            mfo_method="PD",
            lloyd_max_iter=lloyd_max_iter,
            min_cluster_size=min_cluster_size,
            radius_scale=radius_scale,
            n_init_retry=n_init_retry,
        )
        self.target_clusters = target_clusters

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64)
        target = self.target_clusters or self.n_clusters
        centers, labels, inertia = self._initial_lloyd(X, self.n_clusters)
        self.history_ = {"inertia": [float(inertia)], "centers": [centers.copy()], "ofm": []}
        while len(centers) < target and len(self.history_["ofm"]) < self.max_iter:
            ofm = self._detect_ofm(X, centers, labels)
            centers = self._fission(X, centers, labels, ofm)
            centers, labels, inertia = self._lloyd_from_centers(X, centers)
            self.history_["ofm"].append(int(ofm))
            self.history_["inertia"].append(float(inertia))
            self.history_["centers"].append(centers.copy())
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = float(inertia)
        self.n_iter_ = len(self.history_["ofm"])
        return self


class FusionOnlyKMeans(FFKMeans):
    def __init__(
        self,
        n_clusters=8,
        target_clusters=None,
        max_iter=30,
        random_state=None,
        mfo_method="PD",
        lloyd_max_iter=3,
        min_cluster_size=10,
        n_init_retry=100,
    ):
        super().__init__(
            n_clusters=n_clusters,
            max_iter=max_iter,
            random_state=random_state,
            ofm_method="SD",
            mfo_method=mfo_method,
            lloyd_max_iter=lloyd_max_iter,
            min_cluster_size=min_cluster_size,
            n_init_retry=n_init_retry,
        )
        self.target_clusters = target_clusters

    def fit(self, X, y=None):
        X = check_array(X, dtype=np.float64)
        target = self.target_clusters or self.n_clusters
        centers, labels, inertia = self._initial_lloyd(X, self.n_clusters)
        self.history_ = {"inertia": [float(inertia)], "centers": [centers.copy()], "mfo": []}
        while len(centers) > target and len(self.history_["mfo"]) < self.max_iter:
            mfo = self._detect_mfo(X, centers, labels)
            centers = self._fusion(centers, mfo)
            centers, labels, inertia = self._lloyd_from_centers(X, centers)
            self.history_["mfo"].append((int(mfo[0]), int(mfo[1])))
            self.history_["inertia"].append(float(inertia))
            self.history_["centers"].append(centers.copy())
        self.cluster_centers_ = centers
        self.labels_ = labels
        self.inertia_ = float(inertia)
        self.n_iter_ = len(self.history_["mfo"])
        return self


def _nearest_labels(X, centers):
    distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.argmin(distances, axis=1)


def _inertia(X, centers):
    distances = ((X[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return float(np.min(distances, axis=1).sum())


def _closest_center_pair(centers):
    best_pair = (0, 1)
    best_dist = np.inf
    for i in range(len(centers) - 1):
        for j in range(i + 1, len(centers)):
            dist = np.linalg.norm(centers[i] - centers[j])
            if dist < best_dist:
                best_dist = dist
                best_pair = (i, j)
    return best_pair


def _squared_distances(data, center):
    if len(data) == 0:
        return np.array([np.inf])
    return ((data - center) ** 2).sum(axis=1)


def _mean_squared_distance(data, center):
    return float(np.mean(_squared_distances(data, center)))


def _sum_squared_distance(data, center):
    return float(np.sum(_squared_distances(data, center)))


def _median_squared_distance(data, center):
    return float(np.median(_squared_distances(data, center)))


FissionFusionKMeans = FFKMeans
