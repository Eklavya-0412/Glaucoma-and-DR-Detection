# ICICC 2027 study guide and reproducibility checklist

## What changed

Earlier work evaluated three fixed preprocessing choices and stress conditions. The new evaluation adds a deterministic whole-image choice, fold-specific thresholds, seven descriptors, four-way paired scores, decision reasons, a retrospective upper bound and a second-observer check. All 420 fixed rows matched the previous quality run exactly for Dice and predicted density. These rows are repeated measurements on the same data. The screen for diabetic retinopathy and glaucoma, candidate lesions, cup and disc routines and prior disease-level AUC values are outside this paper. The new rule is an experiment in the evaluation scripts. The application default remains CLAHE.

## Outline and exhibit inventory

|Section|Objective|Evidence|
|---|---|---|
|1 Introduction|Separate predicting difficulty from predicting improvement|Two paired comparisons, achieved gain and upper bound|
|2 Related work|Locate overlap and explain the remaining question|Selector_Literature.md includes comparison table and 24 references and Table 1|
|3 Methods|Explain the four arms and an identical downstream extractor|Table 2 and ordered branch rule|
|4 Setup|Define the study unit, reference, splits, metrics and uncertainty|protocol.json and runs.csv|
|5 Results|Show performance and uncertainty, decisions and failures|Tables 3-4, Fig. 1 and Fig. 2|
|5.4 Stress tests|Track repeat measurements as quality changes|Tables 5-6, comparison.csv, stress.csv and frequencies.csv|
|6 Conclusion|State scope and decision on switching|Independent replication before further tuning|

The paper combines selection counts, local contrast and individual differences in Fig. 1. Fig. 2 displays the actual HE output once because the selector returned it unchanged. The ordered rule and numerical tables replace redundant flow diagrams and bar charts. Both PNGs are exported at 400 dpi. Spread and intervals for every metric appear in metrics.csv.

## Replication

Use the included backend directory from the archive or the working project. The original images are excluded. Obtain STARE under its applicable terms from https://cecas.clemson.edu/~ahoover/stare/ and preserve the original PPM files. In an isolated Python 3.13.7 environment run the following from backend. Skip preparation if data are already present. The preparation utility may download additional STARE archives. Set FUNDUS_DATA_DIR to the parent of stare if using a separate data directory. Leave FUNDUS_MAX_SIDE at its default 1000. To preserve supplied records, use a new FUNDUS_OUTPUT_DIR for a fresh run.

```powershell
python -m pip install -r requirements.txt
python -m scripts.prepare_stare
python -m scripts.evaluate_quality
python -m scripts.evaluate_selector
python -m scripts.selector_report
python -m scripts.selector_observer
```

Recorded numerical package versions are in protocol.json. The repository requirements are ranges. Match the recorded versions for comparisons. Check the 20 matching identifiers in data/stare/images, data/stare/vessels/ah and data/stare/vessels/vk. Reference masks use the maximum channel, nearest-neighbour alignment if necessary and threshold above 127 for byte masks or above zero for 0/1 masks. No spatial transformation is applied to simulated variants. The primary score uses full-precision confusion counts. The shared evaluation routine stores other rates and response AUC to four decimals per image. Scikit-learn computes ROC area only. No estimator is trained.

The output directory is outputs/_evaluation/selector. runs.csv holds all 560 primary-reference rows and native.csv contains 20 paired originals. protocol.json gives exact fold membership and thresholds. The decision path is in reason. Uniform field is shorthand for L at or below the development median. Edge density uses Gaussian smoothing at 1.4 pixels, a high Canny threshold of at least 10 from the 90th percentile of positive interior L1 Sobel magnitudes and a low threshold of at least 5 or 40% of the high threshold, truncated to integers. Local contrast and edges exclude a further four pixels around the valid boundary. Laplacian variance and noise exclude three. Noise uses the absolute mean response magnitude of the outer product of [1, −2, 1] with itself scaled by sqrt(pi/2)/6.

selector_report checks fold separation, thresholds, best development arm, exact branch correspondence and, when present, legacy scores. hindsight.csv uses AH labels only for analysis. groups.csv summarizes the decision paths. correlations.csv contains unadjusted descriptive Spearman coefficients. paired.csv contains exact sign tests with ties omitted and Holm correction. observer_vk.csv contains 80 post hoc original-image evaluations. The second observer supplies a different reference for the same photographs, not a new dataset.

Run `python backend/scripts/compare_selector.py` from the repository root to regenerate comparison.csv from the frozen results. Each row reports a separate condition. The post hoc maximum is computed per image before averaging.

## Final review

- [x] Checked image and mask availability, folds, branch choices, fixed-run agreement, outcome direction and primary figure content.
- [x] Kept the strongest baseline, disclosed historic parameter selection, and separated simulation and observer sensitivity from independent replication.
- [x] Included uncertainty, tied outcomes, per-image differences, a failure case, limits on available improvement and a targeted literature comparison. No priority or clinical claim.
- [x] Removed personal details from the manuscript. References and citations use consistent numerical identifiers for this working draft.
- [ ] Before submission, apply the official LNNS Word template and check the rendered page count against the current ICICC instructions. Working target is at most ten pages including references. Verify headings, reference ordering, line wrapping, equations, captions and effective resolution.
- [ ] Verify the current call, deadlines, permitted supplements, anonymity, disclosure rules and similarity report at https://www.icicc-conf.com/. No similarity scan or submission has been performed.
- [ ] Confirm image reuse permission for Fig. 2, author approvals and any required ethics, funding, dataset and AI-use statements. Review the archive separately for identifying code or metadata before any anonymous upload.
- [ ] Prioritize an untouched annotated dataset. Freeze preprocessing, scale conversion and selector calibration in advance. Group by patient if possible. Keep this result as exploratory if replication is unavailable.
