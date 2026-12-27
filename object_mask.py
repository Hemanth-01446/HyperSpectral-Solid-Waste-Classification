"""Stage 1: automatic pseudo-labelling of object vs background pixels.
K-means (k=2) per training image gives pseudo-labels (one object per frame, so the smaller
cluster is taken as the object); an SVM trained on them is a fast mask predictor for new frames."""
import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from preprocessing import fix_bad_channels, bin_features


def _flat(cube):
    b = bin_features(fix_bad_channels(cube), window=5)
    return b.reshape(-1, b.shape[-1])


def kmeans_pseudo_mask(cube, seed=0):
    x = _flat(cube)
    x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-9)     # shape-based, illumination-robust
    km = KMeans(2, n_init=3, random_state=seed).fit(x)
    obj = np.argmin(np.bincount(km.labels_, minlength=2))
    return (km.labels_ == obj).reshape(cube.shape[:2])


def fit_mask_svm(images, per_image=60, seed=0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    for im in images:
        m = kmeans_pseudo_mask(im["cube"], seed)
        f = _flat(im["cube"]); f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
        m = m.ravel()
        for cls in (0, 1):
            idx = np.flatnonzero(m == cls)
            if len(idx):
                pick = rng.choice(idx, min(per_image, len(idx)), replace=False)
                X.append(f[pick]); y.append(np.full(len(pick), cls))
    svm = make_pipeline(StandardScaler(), SVC(C=10, gamma="auto"))
    return svm.fit(np.vstack(X), np.concatenate(y))


def predict_mask(svm, cube):
    f = _flat(cube); f = f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-9)
    return svm.predict(f).reshape(cube.shape[:2]).astype(bool)
