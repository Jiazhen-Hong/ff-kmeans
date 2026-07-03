from sklearn.datasets import make_blobs

from ffkm import FFKMeans


X, _ = make_blobs(
    n_samples=[200, 200, 2000, 2000, 2000],
    centers=[[-8, 0], [-8, 4], [0, 0], [4, 0], [8, 0]],
    cluster_std=[0.5, 0.5, 1.2, 1.2, 1.2],
    random_state=0,
)

model = FFKMeans(
    n_clusters=5,
    random_state=0,
    ofm_method="SD",
    mfo_method="PD",
)
labels = model.fit_predict(X)

print(model.cluster_centers_)
print(model.inertia_)
print(model.history_["inertia"])
print(labels[:10])
