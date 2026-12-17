# Retinal vessel study

Start with the [Springer-style sample](Springer_Fundus_Study.pdf) or [editable Word version](Springer_Fundus_Study.docx). The sample is anonymous and uses general proceedings typography. Check the selected publisher template before submission.

## Current study

[Compare both observers and all perturbations](results/selector/comparison.csv) · [Reproduce the comparison](../backend/scripts/compare_selector.py)

- [Manuscript source](Selector_Manuscript.md) with [paired results](figures/paired.png) and [failure case](figures/case.png)
- [Detailed literature review and 24 references](Selector_Literature.md)
- [Protocol, outline, and submission checklist](Selector_Protocol.md)
- [Image-level results](results/selector/native.csv), [paired tests](results/selector/paired.csv), [thresholds and folds](results/selector/protocol.json), [second observer](results/selector/observer_vk.csv)
- [All selector outputs](results/selector) and [earlier fixed-method comparison](results/quality)

The selector switched away from CLAHE five times and decreased overlap each time. Even retrospectively selecting the best of the three outputs per image yielded only 0.0027 additional mean F1 over CLAHE. All results are exploratory. The application continues to use CLAHE by default.

To reproduce the experiment, follow the [protocol](Selector_Protocol.md) from the repository's backend directory. Generated runs go under outputs/_evaluation. The tables here are a frozen snapshot. The data directory is excluded from Git.

## Earlier work and reading material

- [Quality and degradation study](ICICC_Fundus_Quality.md) covers the three fixed methods before adaptive selection.
- [Reading guide](Fundus_Quality_Reading_Guide.md) and [PDF](Fundus_Quality_Reading_Guide.pdf)
- [Publication review](Fundus_Publication_Review.md) records an earlier assessment of scope, reference labels and venue options. Conference dates in it are historical.
- [Image processing study notes](IVP_Techniques_Study_Notes.pdf)

The earlier review describes issues discovered before the DR reference parser changed. Its screening estimates do not represent the current exclusion rules. Vessel scores use manual vessel masks and do not evaluate disease diagnosis.
