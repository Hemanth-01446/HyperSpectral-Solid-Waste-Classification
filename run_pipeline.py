"""End-to-end pipeline + ablation (mirrors Tables 3-6 of the paper).
   python run_pipeline.py               -> synthetic data
   python run_pipeline.py --data DIR    -> real data (see real_data.py)"""
import argparse, json, time
import numpy as np
from sklearn.metrics import f1_score, accuracy_score
from synthetic import make_dataset, CLASSES, BG
from preprocessing import build_features
from object_mask import fit_mask_svm, predict_mask, kmeans_pseudo_mask
from models import fit_model, HAVE_XGB

CAP = 1500          # max pixels per class (the paper also caps class size)


def split_train_val(train, frac=0.25, seed=0):
    objs = sorted({im["obj"] for im in train}); rng = np.random.default_rng(seed)
    val_objs = set(rng.choice(objs, int(len(objs) * frac), replace=False))
    return [i for i in train if i["obj"] not in val_objs], [i for i in train if i["obj"] in val_objs]


def pixel_table(images, svm, norm, binning, use_mask, seed=0):
    """Flatten images to (X, y). Labels come from the SVM mask (automatic labelling) for training."""
    rng = np.random.default_rng(seed); X, y = [], []
    for im in images:
        f = build_features(im["cube"], norm, binning); f = f.reshape(-1, f.shape[-1])
        if use_mask:
            m = predict_mask(svm, im["cube"]).ravel()
            lab = np.where(m, im["cls"], BG)
        else:
            lab = im["labels"].ravel()
        X.append(f); y.append(lab)
    X, y = np.vstack(X), np.concatenate(y)
    keep = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:CAP] for c in np.unique(y)])
    return X[keep], y[keep]


def evaluate(model, images, svm, norm, binning, thr=0.0):
    """Pixel-level macro-F1 against true labels; object-level accuracy via majority vote in the SVM mask."""
    yt, yp, obj_t, obj_p = [], [], [], []
    for im in images:
        f = build_features(im["cube"], norm, binning); f = f.reshape(-1, f.shape[-1])
        p = model.predict_proba(f); pred = model.classes_[p.argmax(1)]
        pred = np.where(p.max(1) >= thr, pred, BG)
        yt.append(im["labels"].ravel()); yp.append(pred)
        m = predict_mask(svm, im["cube"]).ravel() & (pred != BG)
        obj_t.append(im["cls"]); obj_p.append(np.bincount(pred[m], minlength=BG + 1).argmax() if m.any() else BG)
    yt, yp = np.concatenate(yt), np.concatenate(yp)
    return dict(pixel_f1=f1_score(yt, yp, average="macro"), pixel_acc=accuracy_score(yt, yp),
                object_acc=accuracy_score(obj_t, obj_p), object_f1=f1_score(obj_t, obj_p, average="macro"))


def main(data=None):
    t0 = time.time()
    ds = data or make_dataset()
    train, val = split_train_val(ds["train"]); test = ds["test"]
    print(f"images  train={len(train)} val={len(val)} test={len(test)}   xgboost={'yes' if HAVE_XGB else 'no (HistGB fallback)'}")

    # ---- Stage 1: automatic labelling + mask model
    svm = fit_mask_svm(train)
    if "labels" in test[0]:
        pk = np.mean([(kmeans_pseudo_mask(i["cube"]) == (i["labels"] != BG)).mean() for i in train[:40]])
        sv = np.mean([(predict_mask(svm, i["cube"]) == (i["labels"] != BG)).mean() for i in test])
        print(f"mask accuracy vs ground truth: k-means pseudo-labels {pk:.3f} | SVM on test {sv:.3f}")

    # ---- Stage 2: ablation (each row adds one step)
    stages = [("baseline (raw, 224 bands)", "none", False, False),
              ("+ pixel normalisation",      "PN",   False, False),
              ("+ band binning (41 feat.)",  "PN",   True,  False),
              ("+ calibration",              "PN",   True,  True)]
    rows, best = [], None
    for name, norm, binning, calib in stages:
        Xtr, ytr = pixel_table(train, svm, norm, binning, use_mask=True)
        model = fit_model(Xtr, ytr, calibrate=calib)
        v = evaluate(model, val, svm, norm, binning); t = evaluate(model, test, svm, norm, binning)
        rows.append((name, v, t)); best = (model, norm, binning)
        print(f"{name:28s} val F1 {v['pixel_f1']:.3f} | test pixel F1 {t['pixel_f1']:.3f}  object acc {t['object_acc']:.3f}")

    # ---- Stage 3: confidence threshold tuned on validation only
    model, norm, binning = best
    grid = [0, .3, .5, .7, .8, .9, .95, .99]
    vs = [evaluate(model, val, svm, norm, binning, g)["pixel_f1"] for g in grid]
    thr = grid[int(np.argmax(vs))]
    v = evaluate(model, val, svm, norm, binning, thr); t = evaluate(model, test, svm, norm, binning, thr)
    rows.append((f"+ threshold ({thr})", v, t))
    print(f"{'+ confidence threshold '+str(thr):28s} val F1 {v['pixel_f1']:.3f} | test pixel F1 {t['pixel_f1']:.3f}  object acc {t['object_acc']:.3f}")
    json.dump([dict(stage=n, val=v, test=t) for n, v, t in rows], open("results.json", "w"), indent=1)
    print(f"done in {time.time()-t0:.0f}s -> results.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--data")
    a = ap.parse_args()
    if a.data:
        from real_data import load_real_dataset
        main(load_real_dataset(a.data))
    else:
        main()
