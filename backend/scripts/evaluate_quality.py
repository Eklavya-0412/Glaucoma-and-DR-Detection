"""Paired quality stress test. Run from backend: python -m scripts.evaluate_quality."""
import cv2
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr

from fundus.config import OUTPUT_DIR
from fundus.datasets import DATASETS
from fundus.imageio import load_mask, load_working_image
from fundus.quality import quality_metrics, to_gray
from fundus.roi import extract_roi
from fundus.vessels import segment_vessels


def conditions(rgb, valid):
    yield "original", "original", rgb
    x = np.linspace(0, 1, rgb.shape[1])[None, :, None]
    center = np.median(rgb[valid], axis=0)
    for level, sigma, gain, shade in (("mild", 1, 0.7, 0.4), ("strong", 2.5, 0.4, 0.75)):
        yield "blur", level, cv2.GaussianBlur(rgb, (0, 0), sigma)
        yield "low_contrast", level, np.rint(center + gain * (rgb - center)).clip(0, 255).astype(np.uint8)
        yield "shading", level, np.rint(rgb * (1 - shade * x)).astype(np.uint8)


def sharpness_associations(df):
    """Descriptive image-level rank correlations for the fixed CLAHE pipeline."""
    scores = df[df.method == "clahe"].set_index("image")
    native = scores[scores.condition == "original"].sort_index()
    blurred = scores[(scores.condition == "blur") & (scores.level == "strong")].sort_index()
    cols = ["sharpness", "rms_contrast", "dice"]
    change = blurred[cols] - native[cols]
    rows = []
    for name, values in (("original", native), ("strong_blur_change", change)):
        for feature in cols[:2]:
            x = values[feature].to_numpy()
            y = values.dice.to_numpy()
            rng = np.random.default_rng(20261211)
            indices = rng.integers(len(x), size=(10000, len(x)))
            x_ranks = rankdata(x[indices], axis=1)
            y_ranks = rankdata(y[indices], axis=1)
            x_ranks -= x_ranks.mean(axis=1, keepdims=True)
            y_ranks -= y_ranks.mean(axis=1, keepdims=True)
            norm = np.linalg.norm(x_ranks, axis=1) * np.linalg.norm(y_ranks, axis=1)
            rho = (x_ranks * y_ranks).sum(axis=1) / norm
            lo, hi = np.nanquantile(rho, [0.025, 0.975])
            rows.append(dict(comparison=name, feature=feature, n=len(x),
                             spearman_rho=spearmanr(x, y).statistic, lo=lo, hi=hi))
    return pd.DataFrame(rows)


def run():
    rows = []
    for record in DATASETS["stare"].records().values():
        if "vessel_ah" not in record.annotations:
            continue
        rgb = load_working_image(record.path).rgb
        roi = extract_roi(rgb)
        valid = roi.valid.astype(bool)
        ref = load_mask(record.annotations["vessel_ah"], valid.shape).astype(bool) & valid
        for condition, level, image in conditions(rgb, valid):
            quality = quality_metrics(to_gray(image), valid)
            for method in ("none", "he", "clahe"):
                pred = segment_vessels(image, valid, int(roi.mask.sum()), enhancement=method).mask & valid
                tp = int((pred & ref).sum())
                rows.append(dict(image=record.image_id, condition=condition, level=level, method=method,
                                 dice=2*tp/(pred.sum()+ref.sum()), recall=tp/ref.sum(),
                                 precision=tp/pred.sum() if pred.any() else np.nan,
                                 density=pred.sum()/valid.sum(), reference_density=ref.sum()/valid.sum(),
                                 rms_contrast=quality["rms_contrast"], sharpness=quality["sharpness_laplacian_var"]))
    df = pd.DataFrame(rows)
    key = ["image", "method"]
    endpoints = ["dice", "recall", "density"]
    originals = df[df.condition == "original"][key + endpoints]
    df = df.merge(originals, on=key, suffixes=("", "_original"), validate="many_to_one")
    out = OUTPUT_DIR / "_evaluation" / "quality"
    out.mkdir(parents=True, exist_ok=True)
    summaries = []
    for (condition, level, method), group in df.groupby(["condition", "level", "method"]):
        row = dict(condition=condition, level=level, method=method, n=len(group))
        rng = np.random.default_rng(20261211)
        sample = rng.integers(len(group), size=(10000, len(group)))
        for col in endpoints:
            delta = (group[col] - group[col + "_original"]).to_numpy()
            lo, hi = np.quantile(delta[sample].mean(axis=1), [.025, .975])
            row.update({col:group[col].mean(), col+"_delta":delta.mean(), col+"_lo":lo, col+"_hi":hi})
        row["sharpness"] = group.sharpness.mean()
        row["rms_contrast"] = group.rms_contrast.mean()
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    df.to_csv(out / "quality_per_image.csv", index=False)
    summary.to_csv(out / "quality_summary.csv", index=False)
    sharpness_associations(df).to_csv(out / "quality_associations.csv", index=False)
    print(summary[summary.method == "clahe"].round(4).to_string(index=False))


if __name__ == "__main__":
    run()
