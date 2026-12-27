"""Loader for your own hyperspectral scans.

Expected layout (one object per frame, objects of train/test physically separate):
    DATA/train/<class_name>/<anything>.npy     # cube (H, W, 224) float
    DATA/test/<class_name>/<anything>.npy
Filenames like  obj017_run2.npy  -> the part before '_' is the object id (else the file is its own object).
ENVI .hdr/.raw files can be converted first:  spectral.open_image(p).load() -> np.save
Class names come from the folder names; the last label (BG) is background.
"""
import os, glob
import numpy as np


def load_real_dataset(root):
    classes = sorted(d for d in os.listdir(os.path.join(root, "train")))
    data = {"train": [], "test": []}
    for split in data:
        for lab, c in enumerate(classes):
            for p in sorted(glob.glob(os.path.join(root, split, c, "*.npy"))):
                cube = np.load(p).astype(np.float32)
                oid = f"{split}:{c}:{os.path.basename(p).split('_')[0]}"
                data[split].append(dict(cube=cube, cls=lab, obj=oid, split=split))   # no pixel labels needed
    print("classes:", classes)
    return data
