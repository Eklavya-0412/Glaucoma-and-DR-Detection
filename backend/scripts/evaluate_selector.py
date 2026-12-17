"""Run from backend with python -m scripts.evaluate_selector."""
from importlib.metadata import version
import json
import platform

import cv2
import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

from fundus.config import OUTPUT_DIR
from fundus.datasets import DATASETS
from fundus.evaluation import pixel_metrics
from fundus.imageio import load_mask, load_working_image
from fundus.quality import quality_metrics, to_gray
from fundus.roi import extract_roi
from fundus.vessels import segment_vessels
from scripts.evaluate_quality import conditions

OUT = OUTPUT_DIR / "_evaluation" / "selector"
SEED = 20261217
METHODS = ("none", "he", "clahe")
FEATURES = ["rms_contrast", "local_contrast", "entropy_bits", "sharpness_laplacian_var",
            "edge_density", "noise_sigma", "illumination"]
METRICS = ["accuracy", "precision", "recall", "specificity", "f1", "iou", "roc_auc", "density"]


def measure(rgb, valid):
    gray = to_gray(rgb)
    values = quality_metrics(gray, valid)
    # Every retained window is entirely within the valid field.
    inner = cv2.erode(valid.astype("uint8"), np.ones((9, 9), np.uint8)).astype(bool)
    g = gray.astype(float) / 255
    variance = cv2.blur(g*g, (9, 9)) - cv2.blur(g, (9, 9))**2
    values["local_contrast"] = np.sqrt(variance[inner].clip(min=0)).mean()
    # Exclude camera rim gradients from the automatic Canny thresholds.
    smooth = cv2.GaussianBlur(gray, (0, 0), 1.4)
    gradient = abs(cv2.Sobel(smooth, cv2.CV_32F, 1, 0)) + abs(cv2.Sobel(smooth, cv2.CV_32F, 0, 1))
    nz = gradient[inner & (gradient > 0)]
    high = max(10, int(np.percentile(nz, 90))) if nz.size else 50
    values["edge_density"] = (cv2.Canny(smooth, max(5, int(.4*high)), high)[inner] > 0).mean()
    means = []
    for band, mask in zip(np.array_split(g, 4), np.array_split(valid, 4)):
        for tile, region in zip(np.array_split(band, 4, axis=1), np.array_split(mask, 4, axis=1)):
            if region.mean() >= .5:
                means.append(tile[region].mean())
    values["illumination"] = np.std(means)
    return {key: values[key] for key in FEATURES}


def choose(q, limits):
    if q["illumination"] > limits["median_light"]:
        return "clahe", "high spatial variation"
    if q["local_contrast"] >= limits["q75"]:
        return "none", "uniform field and high local contrast"
    if q["local_contrast"] <= limits["q25"]:
        return "he", "uniform field and low local contrast"
    return "clahe", "intermediate local contrast"


def summarize(data):
    native = data[data.condition == "original"]
    scores = native.pivot(index="image", columns="method", values="f1")
    sample = np.random.default_rng(SEED).integers(len(scores), size=(10000, len(scores)))
    summary = []
    for method, group in native.groupby("method"):
        for key in METRICS:
            values = group.sort_values("image")[key].to_numpy()
            lo, hi = np.quantile(values[sample].mean(axis=1), [.025, .975])
            summary.append(dict(method=method, metric=key, mean=values.mean(),
                                sd=values.std(ddof=1), lo=lo, hi=hi))
    pd.DataFrame(summary).to_csv(OUT / "metrics.csv", index=False)
    pairs = []
    for method in METHODS:
        delta = (scores.adaptive - scores[method]).to_numpy()
        wins, losses = int(sum(delta > 0)), int(sum(delta < 0))
        lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975])
        p = binomtest(wins, wins+losses).pvalue if wins+losses else 1.
        pairs.append(dict(baseline=method, delta=delta.mean(), lo=lo, hi=hi, wins=wins,
                          losses=losses, ties=len(delta)-wins-losses, exact_p=p))
    pairs = pd.DataFrame(pairs).sort_values("exact_p")
    pairs["holm_p"] = (pairs.exact_p * np.arange(len(pairs), 0, -1)).cummax().clip(upper=1)
    pairs.to_csv(OUT / "paired.csv", index=False)
    scores["delta"] = scores.adaptive - scores.clahe
    quality = native[native.method == "adaptive"].set_index("image")
    table = scores.join(quality[["fold", "selected", "reason"] + FEATURES])
    table.to_csv(OUT / "native.csv")
    correlations = []
    for feature in FEATURES:
        correlations.append({"feature":feature, **{key:spearmanr(table[feature], table[key]).statistic
                             for key in [*METHODS, "adaptive", "delta"]}})
    pd.DataFrame(correlations).to_csv(OUT / "correlations.csv", index=False)
    data.groupby(["condition", "level", "method"])[METRICS].mean().to_csv(OUT / "stress.csv")
    print(pairs.to_string(index=False))
    print(table.selected.value_counts())


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    records = sorted((r for r in DATASETS["stare"].records().values() if "vessel_ah" in r.annotations),
                     key=lambda r: r.image_id)
    images = {}
    for record in records:
        rgb = load_working_image(record.path).rgb
        roi = extract_roi(rgb)
        ref = load_mask(record.annotations["vessel_ah"], roi.valid.shape)
        images[record.image_id] = (rgb, roi, ref)
    original = pd.DataFrame.from_dict({key:measure(rgb, roi.valid)
                                      for key,(rgb,roi,_) in images.items()}, orient="index")
    folds = np.array_split(np.random.default_rng(SEED).permutation(original.index), 5)
    rows, splits = [], []
    for fold, test in enumerate(folds, 1):
        dev = original.drop(test)
        limits = dict(q25=dev.local_contrast.quantile(.25), q75=dev.local_contrast.quantile(.75),
                      median_light=dev.illumination.median())
        splits.append(dict(fold=fold, development=list(dev.index), test=list(test), **limits))
        for image in test:
            rgb, roi, ref = images[image]
            for condition, level, variant in conditions(rgb, roi.valid):
                q = measure(variant, roi.valid)
                selected, reason = choose(q, limits)
                for method in (*METHODS, "adaptive"):
                    actual = selected if method == "adaptive" else method
                    v = segment_vessels(variant, roi.valid, int(roi.mask.sum()), enhancement=actual)
                    metrics = pixel_metrics(v.mask, ref, roi.valid, v.response)
                    # Use full precision for paired comparisons.
                    metrics["f1"] = metrics["dice"] = 2*metrics["TP"]/(2*metrics["TP"]+metrics["FP"]+metrics["FN"])
                    rows.append(dict(image=image, fold=fold, condition=condition, level=level,
                                     method=method, selected=actual, reason=reason if method=="adaptive" else "fixed",
                                     density=v.mask[roi.valid].mean(), **q, **metrics))
    data = pd.DataFrame(rows)
    data.to_csv(OUT / "runs.csv", index=False)
    metadata = dict(seed=SEED, folds=splits, python=platform.python_version(), opencv=cv2.__version__,
                    packages={p:version(p) for p in ["numpy","scipy","pandas","scikit-image","scikit-learn"]})
    (OUT / "protocol.json").write_text(json.dumps(metadata, indent=2))
    summarize(data)


if __name__ == "__main__":
    main()
