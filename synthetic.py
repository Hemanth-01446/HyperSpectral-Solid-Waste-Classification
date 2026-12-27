"""Synthetic hyperspectral conveyor data (900-1700 nm, 224 bands).

Only a stand-in so the pipeline can be developed and tested without the paper's
private dataset. Spectra are illustrative, not real measurements. Mimics:
  * material families with similar spectra (PE films, PET bottles, paper)
  * per-object variation, so train/test are split by OBJECT (no leakage)
  * illumination gain + spatial gradient, sensor noise, defective channels
  * motion blur / partial objects at frame edges (moving belt)
"""
import numpy as np

CLASSES = ["HDPE_blown", "HDPE_film", "LDPE_blown", "LDPE_film", "LLDPE_film",
           "PET_bottle_white", "PET_bottle_non_food", "PET_bottles", "PET_bottle_oil",
           "PET_not_bottle", "PETG", "PP", "PS", "Textile", "Tetrapak",
           "Cellulose_paper_white", "Cellulose_paper_other", "Cellulose_cardboard"]
BG = len(CLASSES)                      # background label = 18
N_BANDS = 224
WL = np.linspace(900, 1700, N_BANDS)

# (family absorption centres in nm, depth) -- illustrative
_FAMILY = {
    "HDPE": [(1210, .55), (1390, .45), (1680, .35)], "LDPE": [(1210, .50), (1390, .45), (1680, .38)],
    "LLDPE": [(1210, .52), (1395, .44), (1680, .36)], "PET": [(1130, .40), (1660, .50), (1420, .25)],
    "PETG": [(1140, .38), (1655, .48), (1430, .30)], "PP": [(1190, .55), (1400, .40), (1650, .30)],
    "PS": [(1140, .45), (1680, .55), (1020, .20)], "Textile": [(1200, .35), (1490, .45), (970, .25)],
    "Tetrapak": [(1210, .40), (1490, .35), (1390, .30)], "Cellulose": [(970, .30), (1200, .35), (1490, .55)],
}
_BASE_LEVEL = {"HDPE": .85, "LDPE": .8, "LLDPE": .78, "PET": .7, "PETG": .68, "PP": .75, "PS": .6,
               "Textile": .55, "Tetrapak": .65, "Cellulose": .8}


def _family(name):
    for k in ("LLDPE", "HDPE", "LDPE", "PETG", "PET", "PP", "PS", "Textile", "Tetrapak", "Cellulose"):
        if name.startswith(k):
            return k


def _gauss(c, w=45.0):
    return np.exp(-0.5 * ((WL - c) / w) ** 2)


def class_prototypes(seed=0):
    rng = np.random.default_rng(seed)
    protos = []
    for name in CLASSES:
        fam = _family(name)
        s = _BASE_LEVEL[fam] * (1 + 0.15 * (WL - 900) / 800 * rng.uniform(-1, 1))
        for c, d in _FAMILY[fam]:
            s = s - d * rng.uniform(0.85, 1.15) * _gauss(c + rng.normal(0, 6)) * s
        protos.append(np.clip(s, 0.02, None))
    return np.stack(protos)                       # (18, 224)


def _object_spectrum(proto, rng, jitter):
    smooth = np.convolve(rng.normal(0, 1, N_BANDS + 40), np.ones(41) / 41, "valid")[:N_BANDS]
    return np.clip(proto * rng.normal(1, jitter) + jitter * 0.25 * smooth, 0.01, None)


def make_image(proto, label, rng, h=20, w=28, jitter=0.12):
    obj = _object_spectrum(proto, rng, jitter)
    belt = 0.12 + 0.03 * np.sin(WL / 130.0) + rng.normal(0, 0.005)
    # object footprint: rectangle possibly cut by frame border; blur along belt axis
    oh, ow = rng.integers(6, 13), rng.integers(8, 17)
    r0, c0 = rng.integers(-oh // 3, h - oh // 2), rng.integers(-2, w - ow + 2)
    alpha = np.zeros((h, w))
    alpha[max(r0, 0):max(r0 + oh, 0), max(c0, 0):max(c0 + ow, 0)] = 1
    k = rng.integers(2, 5)                        # motion blur length
    alpha = np.apply_along_axis(lambda x: np.convolve(x, np.ones(k) / k, "same"), 0, alpha)
    if alpha.max() < 0.5:                          # ensure object is visible
        alpha[h // 2 - 2:h // 2 + 2, w // 2 - 3:w // 2 + 3] = 1
    cube = alpha[..., None] * obj + (1 - alpha[..., None]) * belt
    # illumination: global gain, lateral gradient, halogen-like spectral shape
    gain = rng.uniform(0.7, 1.3) * (1 + rng.uniform(-.2, .2) * np.linspace(-1, 1, w))[None, :, None]
    lamp = 1 + 0.25 * np.sin((WL - 900) / 800 * np.pi)
    cube = cube * gain * lamp
    cube = cube + rng.normal(0, 0.008, cube.shape)
    for ch in rng.choice(np.arange(3, N_BANDS - 3), 2, replace=False):   # defective sensor channels
        cube[..., ch] = rng.choice([0.0, 1.5])
    labels = np.where(alpha > 0.5, label, BG).astype(np.int16)
    return cube.astype(np.float32), labels, (alpha > 0.5)


def make_dataset(n_train_obj=14, n_test_obj=6, runs=2, seed=0):
    """Objects are generated separately per split -> train/test never share an object."""
    protos = class_prototypes(seed)
    data = {"train": [], "test": []}
    oid = 0
    for split, n_obj, sd in (("train", n_train_obj, seed + 1), ("test", n_test_obj, seed + 2)):
        rng = np.random.default_rng(sd)
        for lab in range(len(CLASSES)):
            for _ in range(n_obj):
                obj_rng_seed = rng.integers(1 << 31)
                for _ in range(runs):                # several passes of the same object
                    r = np.random.default_rng(obj_rng_seed + rng.integers(1000))
                    cube, labels, alpha = make_image(protos[lab], lab, r)
                    data[split].append(dict(cube=cube, labels=labels, cls=lab, obj=oid, split=split))
                oid += 1
    return data
