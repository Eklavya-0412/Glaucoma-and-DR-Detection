# Choosing fundus preprocessing for retinal vessel extraction

**Scope and method.** This targeted narrative review covers fundus quality, enhancement, vessel extraction and evaluation. The update searched PubMed, publisher pages and open full texts using combinations of retinal vessel segmentation, STARE, DRIVE, preprocessing, CLAHE, morphological reconstruction, enhancement, reliability and resolution. It prioritizes research since 2022 and retains foundational algorithms. Abstracts support some method and result summaries. The review has no registered search protocol or exhaustive screening count. It cannot establish priority or a pooled effect.

**Main conclusion.** Across the three available outputs, the most useful comparison is how often a different operation wins on the same photograph and by how much. The same image can have poor overlap under every method. In this situation a reliable estimate of difficulty may still lead to an unsuccessful switch.

[Paper](Springer_Fundus_Study.pdf) · [Image-level decisions](results/selector/native.csv) · [Condition and observer comparison](results/selector/comparison.csv)

## What the literature supports

The question for this paper is whether measurements taken from a photograph before enhancement can predict which of three choices will give the best vessel mask under a fixed extraction algorithm. The three choices are no enhancement, global histogram equalization (HE) and contrast-limited adaptive histogram equalization (CLAHE). The strongest comparison is against the best single choice selected on development images. A photograph can look clearer and still yield more false vessel pixels at the optic disc or near lesions.

### Closest comparisons

| Study | What overlaps | What to test in this project |
|---|---|---|
| Owler and Rockett [4] | Compared unprocessed inputs, bias correction, CLAHE and their combination with a modified U-Net. Differences were limited for several outcomes, with sensitivity a notable exception. | Keep a no-enhancement arm. Pair results by photograph and show how much precision is lost for any increase in sensitivity. Their model and training conditions differ from the classical extractor. |
| Arulraj et al. [19] | Modified the neighbourhood operation within CLAHE for retinal contrast enhancement. | Distinguish local adaptation within an operator from choosing an operator for an entire photograph. Include their variant as a future comparator if its implementation can be reproduced. |
| Ghislain et al. [10] | Combined contrast enhancement, curvelets, morphology and thresholding for unsupervised vessel extraction. | The individual operations have prior art. Isolate the contribution of the selection rule by leaving downstream parameters unchanged. |
| Veiga et al. [16] and Gonçalves et al. [1] | Combine image quality measures or review grading criteria for diabetic retinopathy. | Define quality relative to vessel extraction. The best branch for a mask does not establish clinical gradability for lesions or the optic nerve. |
| Zhou et al. [2] and Giesser et al. [3] | AutoMorph integrates quality assessment, segmentation and vascular measurement. A repeatability study examined 76 outputs and found that high pixel accuracy could coexist with unreliable measurements. | Measure stability of a prespecified vascular feature on repeat photographs before making claims about repeatability. A single annotated photograph cannot answer that question. |

These papers establish substantial overlap in purpose and components. This targeted review did not establish priority for an image-level choice among the three branches. A defensible contribution is an auditable comparison of the choices, including cases where selection fails. Avoid a claim that quality-aware fundus processing is new.

### What Li et al. contribute

Li et al. [12] use frequency information to obtain a training signal from degraded photographs themselves. The network learns representations that retain retinal structure and couples this learning to image enhancement. Self-supervision removes the need for paired clean targets in their approach. GFE-Net still learns neural parameters. Its useful lesson here is to test whether enhancement preserves structures needed by the next operation.

A classical follow-up could compare an original-image high-frequency energy ratio with the existing quality measurements. Use a common resolution, exclude the field boundary and specify the frequency bands before inspecting test masks. Blur may suppress fine detail, while noise and sharp lesions can raise high-frequency energy. Immerkær [17] explicitly describes the risk of counting thin lines as noise. Test the added measurement by removing it and repeating the same held-out comparison. Call it a frequency statistic, and reserve the term self-supervised learning for an actual learning objective.

### Reading the classical methods

Global HE uses the cumulative intensity distribution across the image. CLAHE uses local histograms, clips excessive bin counts and interpolates between tiles [5,18]. Restricting the histogram to the retinal field can change the mapping considerably, so specify how the black surround enters each branch. Otsu's method [14] chooses a gray-level split by optimizing between-class variance. A fixed Otsu procedure can produce a different numerical threshold for every branch.

Matched filters [6] look for dark vessel profiles across orientations. Hoover et al. [7] combined their response with local threshold probing and provide the historical STARE comparison. Gabor wavelets capture orientation and scale, but the published Soares pipeline [8] also trained a classifier. A thresholded Gabor response would be a separate baseline. Frangi vesselness [9] uses Hessian eigenvalues across scales to identify tubular structures. Check polarity for dark vessels and report scales in pixels at the evaluated resolution. Morphological closing minus the input highlights dark structures smaller than the structuring element. Width, orientation and border handling can therefore change the observed benefit of contrast enhancement. Fraz et al. [15] survey these families. U-Net [11] is background for comparison only.

### Evidence needed before extending the claim

1. For each photograph, retain all three Dice values. A retrospective oracle takes their maximum using the annotation. Its advantage over the best fixed arm estimates how much improvement selection could possibly deliver. Report the achieved gain and remaining oracle gap separately.
2. Choose cutoffs, quality weights and the fixed comparator using development images only. If existing STARE results informed the design, label them exploratory. Evaluate locked code on an untouched source. FIVES [13] offers 800 annotated photographs across four groups, including diabetic retinopathy and glaucoma. Check field masks, resolution, annotation conventions and patient grouping before transfer.
3. Report paired changes, confidence intervals resampled by independent patient where identifiers allow, branch counts, losses and ties. For STARE, name the primary observer and use the second annotation as a sensitivity analysis. Never use either manual vessel mask to derive the input region or select a branch at inference.
4. Show a case where processing hurts. Inspect fine branches, lesion edges and the optic disc. A separate reacquisition rule would need independent clinical quality labels and explicit estimates of false rejection and false acceptance. Disease screening and referral decisions require their own reference standards.


## Detailed comparison of the evidence

### What is the target of a quality measurement?

A fundus photograph can be suitable for locating the optic disc yet provide too little information to trace a thin branch. Gonçalves et al. [1] review assessment in the context of diabetic retinopathy, where field coverage and visibility of relevant structures matter. Veiga et al. [16] motivate combining complementary quality measurements. Neither use case supplies labels for choosing HE on a particular photograph. That decision requires the relative performance of HE and its competitors.

The distinction can be checked directly. For the 20 original images, local contrast had a Spearman correlation of 0.638 with fixed CLAHE F1 and 0.138 with the selector’s gain over CLAHE. The latter comparison includes 15 exact ties. It gives weak evidence about how to choose an alternative. The local contrast statistic also depends on branch density and camera scale. A visibly sharp retina with relatively few vessels may therefore have lower average local variation than a more textured image.

### How much of the performance difference comes from enhancement?

Owler and Rockett [4] compared four preprocessing strategies, including bias correction and CLAHE, using a modified U-Net. Sensitivity was more responsive to these changes than several aggregate measures. In our paired comparison, switching from unchanged green to fixed CLAHE raised sensitivity by 0.0745 but lowered precision by 0.0446. A higher fraction of the reference network was recovered at the cost of a larger share of false positives among predicted vessels. The two experiments support reporting both quantities, while their different extractors prevent a shared estimate of effect size.

Arulraj et al. [19] modify how CLAHE uses neighbourhood information. Their question concerns how local enhancement should work. Our decision takes place one level earlier and assigns a single method to the full image. Under asymmetric shading, a global decision cannot choose different branches for the bright and dark halves. A useful extension would report left- and right-half sensitivity with the same reference mask and matched original photograph, before considering a more complicated local rule.

### Classical pipelines closest to this implementation

|Study|Processing choices|What the comparison can isolate|
|---|---|---|
|Chaudhuri et al. [6] and Hoover et al. [7]|Oriented vessel profiles, with local probing in the latter study|Whether orientation and vessel continuity recover branches missed by an isotropic operator|
|Frangi et al. [9]|Scale-dependent Hessian response for tubular structures|Whether dark-ridge geometry provides a different ordering of candidate pixels|
|Abdushkour et al. [22]|Morphological reconstruction and two thresholds on DRIVE and STARE|Whether weak vessel segments attached to stronger evidence survive thresholding|
|Ghislain et al. [10]|Curvelet processing with CLAHE, top-hat, Otsu and filter-based cleanup|Whether an alternative response and cleanup recover more true vessels at a similar background error rate|
|Present study|Three green-channel inputs, average black-hat response, Otsu and fixed component removal|Effect of input selection with subsequent operations held constant|

A useful diagnostic is to inspect the continuous response before binarization. If a reference branch has a strong response but is absent from the final mask, the threshold or minimum component size deserves attention. When the response is weak along the entire branch, changing the filter scale or orientation is more plausible. This distinction is testable by saving masks immediately before and after the 60-pixel cleanup and counting the annotated vessel pixels removed. We have not measured that loss yet.

### Published STARE values and the limits of cross-paper comparisons

|Source|Sensitivity|Specificity|Accuracy|Interpretation|
|---|---:|---:|---:|---|
|Ghislain et al. [10], published STARE results|0.7028|0.9755|0.9507|Independent implementation and evaluation|
|This study, fixed CLAHE against AH|0.6715|0.9790|0.9465|Mean across 20 eroded retinal fields|
|This study, selector against AH|0.6352|0.9806|0.9444|Same images, observer and evaluation pixels as fixed CLAHE|

The last two rows support a paired difference. The first provides context. Even when two authors name the same dataset, their masks, observer, border policy, image scaling and aggregation can differ. Kovács and Fazekas [20] identified evaluation inconsistencies across the DRIVE literature. Including black background can reward a method for classifying pixels outside the retina. Pooling counts also gives more weight to large fields. We therefore avoid declaring a cross-study winner or reconstructing an unreported F1 from average sensitivity and specificity.

### What recent learned systems teach a classical study

Galdran et al. [21] examined how simple segmentation architectures compare with more complex alternatives and assessed transfer across datasets. The relevant control here is a strong, fixed CLAHE baseline under equal evaluation conditions. The proposed selector improves on HE alone, but HE had the lowest original-image mean F1. A comparison against that branch alone would exaggerate the usefulness of switching.

Lin et al. [23] used synthetic degradation on DRIVE test photographs and evaluated enhancement through downstream U-Net masks. This establishes prior work on measuring the consequences of restoration through segmentation. Our narrower question is how often a predetermined rule actually captures the available gain. A method can preserve visually compelling details and still introduce edges that an operator interprets as vessels. Li et al. [12] make preservation of structure an explicit learning objective. The corresponding non-learning experiment would measure reference-branch recovery and false positives after each classical transformation.

### Width, scale and measurement reliability

Amarnath [24] studied resizing across five datasets and found that thin-vessel sensitivity changed with resolution even where overall Dice was relatively stable. In our pipeline, resizing changes what a 7-pixel black-hat or a 9-pixel contrast window represents. A follow-up should estimate widths from manual masks at native resolution and record the scaling transformation. Use the same width bins for every method on each photograph. Define bins on development data and report the denominator in each bin. Image pixel width alone cannot establish physical vessel calibre.

Zhou et al. [2] connect segmentation to downstream vascular features. Giesser et al. [3] studied 44 participants within visits and 28 across visits. Although agreement in segmentation accuracy remained at least 97%, intervisit intraclass correlations across their outputs ranged from 0.31 to 0.99. Their agreement scores compare repeat acquisitions. Our AH and VK checks compare two labels for one acquisition. Controlled shading decreased mean predicted vessel area from 8.93% to 7.68% while the reference geometry stayed fixed. This quantifies sensitivity to illumination. Demonstrating repeatability requires new acquisitions.

## Comparison using the stored predictions

The following values are descriptive recalculations from the frozen experiment. Each row contains the same 20 original photographs or one transformation of them. For each photograph the retrospective ceiling takes the maximum F1 among the three fixed branches, then averages those maxima. W/T/L counts selector wins, ties and losses against CLAHE.

|Reference and condition|Fixed CLAHE|Selector|Retrospective ceiling|W/T/L|
|---|---:|---:|---:|---:|
|AH original|0.7213|0.6993|0.7240|0/15/5|
|VK original|0.6429|0.6185|0.6453|0/15/5|
|AH mild blur|0.7099|0.6889|0.7121|0/16/4|
|AH strong blur|0.6468|0.5997|0.6487|0/10/10|
|AH mild contrast loss|0.7192|0.6633|0.7205|0/8/12|
|AH strong contrast loss|0.7082|0.6344|0.7112|2/0/18|
|AH mild shading|0.7126|0.7126|0.7167|0/20/0|
|AH strong shading|0.6811|0.6811|0.6817|0/20/0|

The strongest contrast reduction is especially informative. HE was chosen on all 20 images and won twice. The rule correctly identified the benefit in those two cases but had no way to separate them from the 18 losses. Under mild shading, every decision stayed with CLAHE even though the retrospective maximum improved by 0.0040 on average. These examples distinguish an overly broad switch from missed opportunities. They also show why the statement that HE never wins must be restricted to original photographs.

Run `python backend/scripts/compare_selector.py` from the repository root to reproduce [the comparison](results/selector/comparison.csv). This analysis reuses stored outcomes and does not add independent observations or confirmatory tests.

## Next study in order of evidential value

1. **Test transfer.** Freeze the current code and calibration policy. Use FIVES [13] or another independent annotated source with patient-level separation where identifiers permit. Report observer policy, field size and resampling before comparisons.
2. **Locate lost vessel pixels.** Compare the masks immediately before and after component removal by reference width. Report false positives alongside sensitivity. This tests a concrete mechanism for the missed branches in im0239.
3. **Test one distinct alternative.** Compare a scale-matched Frangi response [9] or reconstruction strategy [22] with the fixed black-hat pipeline. Hold the input constant and document which later steps differ. Calculate the retrospective ceiling again before designing another selector.
4. **Separate clinical questions.** Evaluate image rejection using independent gradability ratings, and measurement repeatability using repeated photographs. Disease detection requires its own reference labels. These outcomes cannot be inferred from vessel F1.

## References

1. Gonçalves, M.B., Nakayama, L.F., Ferraz, D., et al.: Image quality assessment of retinal fundus photographs for diabetic retinopathy in the machine learning era: a review. Eye 38(3), 426–433 (2024). https://doi.org/10.1038/s41433-023-02717-3
2. Zhou, Y., Wagner, S.K., Chia, M.A., Zhao, A., Woodward-Court, P., Xu, M., Struyven, R., Alexander, D.C., Keane, P.A.: AutoMorph: Automated Retinal Vascular Morphology Quantification Via a Deep Learning Pipeline. Transl. Vis. Sci. Technol. 11(7), 12 (2022). https://doi.org/10.1167/tvst.11.7.12
3. Giesser, S.D., Turgut, F., Saad, A., et al.: Evaluating the Impact of Retinal Vessel Segmentation Metrics on Retest Reliability in a Clinical Setting: A Comparative Analysis Using AutoMorph. Invest. Ophthalmol. Vis. Sci. 65(13), 24 (2024). https://doi.org/10.1167/iovs.65.13.24
4. Owler, J., Rockett, P.: Influence of background preprocessing on the performance of deep learning retinal vessel detection. J. Med. Imaging 8(6), 064001 (2021). https://doi.org/10.1117/1.JMI.8.6.064001
5. Zuiderveld, K.: Contrast limited adaptive histogram equalization. In: Heckbert, P.S. (ed.) Graphics Gems IV, pp. 474–485. Academic Press (1994). https://doi.org/10.1016/B978-0-12-336156-1.50061-6
6. Chaudhuri, S., Chatterjee, S., Katz, N., Nelson, M., Goldbaum, M.: Detection of blood vessels in retinal images using two-dimensional matched filters. IEEE Trans. Med. Imaging 8(3), 263–269 (1989). https://doi.org/10.1109/42.34715
7. Hoover, A., Kouznetsova, V., Goldbaum, M.: Locating blood vessels in retinal images by piecewise threshold probing of a matched filter response. IEEE Trans. Med. Imaging 19(3), 203–210 (2000). https://doi.org/10.1109/42.845178
8. Soares, J.V.B., Leandro, J.J.G., Cesar Júnior, R.M., Jelinek, H.F., Cree, M.J.: Retinal vessel segmentation using the 2-D Gabor wavelet and supervised classification. IEEE Trans. Med. Imaging 25(9), 1214–1222 (2006). https://doi.org/10.1109/TMI.2006.879967
9. Frangi, A.F., Niessen, W.J., Vincken, K.L., Viergever, M.A.: Multiscale vessel enhancement filtering. In: MICCAI 1998. LNCS, vol. 1496, pp. 130–137. Springer (1998). https://doi.org/10.1007/BFb0056195
10. Ghislain, F., Beaudelaire, S.T., Daniel, T.: An accurate unsupervised extraction of retinal vasculature using curvelet transform and classical morphological operators. Comput. Biol. Med. 178, 108801 (2024). https://doi.org/10.1016/j.compbiomed.2024.108801
11. Ronneberger, O., Fischer, P., Brox, T.: U-Net: Convolutional Networks for Biomedical Image Segmentation. In: MICCAI 2015. LNCS, vol. 9351, pp. 234–241. Springer (2015). https://doi.org/10.1007/978-3-319-24574-4_28
12. Li, H., Liu, H., Fu, H., Xu, Y., Shu, H., Niu, K., Hu, Y., Liu, J.: A generic fundus image enhancement network boosted by frequency self-supervised representation learning. Med. Image Anal. 90, 102945 (2023). https://doi.org/10.1016/j.media.2023.102945
13. Jin, K., Huang, X., Zhou, J., Li, Y., Yan, Y., Sun, Y., Zhang, Q., Wang, Y., Ye, J.: FIVES: A Fundus Image Dataset for Artificial Intelligence based Vessel Segmentation. Sci. Data 9(1), 475 (2022). https://doi.org/10.1038/s41597-022-01564-3
14. Otsu, N.: A threshold selection method from gray-level histograms. IEEE Trans. Syst. Man Cybern. 9(1), 62–66 (1979). https://doi.org/10.1109/TSMC.1979.4310076
15. Fraz, M.M., Remagnino, P., Hoppe, A., Uyyanonvara, B., Rudnicka, A.R., Owen, C.G., Barman, S.A.: Blood vessel segmentation methodologies in retinal images – a survey. Comput. Methods Programs Biomed. 108(1), 407–433 (2012). https://doi.org/10.1016/j.cmpb.2012.03.009
16. Veiga, D., Pereira, C., Ferreira, M., Gonçalves, L., Monteiro, J.: Quality evaluation of digital fundus images through combined measures. J. Med. Imaging 1(1), 014001 (2014). https://doi.org/10.1117/1.JMI.1.1.014001
17. Immerkær, J.: Fast noise variance estimation. Comput. Vis. Image Underst. 64(2), 300–302 (1996). https://doi.org/10.1006/cviu.1996.0060
18. Pizer, S.M., Amburn, E.P., Austin, J.D., et al.: Adaptive histogram equalization and its variations. Comput. Vis. Graph. Image Process. 39(3), 355–368 (1987). https://doi.org/10.1016/S0734-189X(87)80186-X
19. Arulraj, A., Mariadhason, J.S., Ronjalis, R.R.: An improved neighbourhood-based contrast limited adaptive histogram equalization method for contrast enhancement on retinal images. Int. J. Ophthalmol. 18(12), 2225–2236 (2025). https://doi.org/10.18240/ijo.2025.12.02
20. Kovács, G., Fazekas, A.: A new baseline for retinal vessel segmentation: Numerical identification and correction of methodological inconsistencies affecting 100+ papers. Med. Image Anal. 75, 102300 (2022). https://doi.org/10.1016/j.media.2021.102300
21. Galdran, A., Anjos, A., Dolz, J., Chakor, H., Lombaert, H., Ben Ayed, I.: State-of-the-art retinal vessel segmentation with minimalistic models. Sci. Rep. 12, 6174 (2022). https://doi.org/10.1038/s41598-022-09675-y
22. Abdushkour, H., Soomro, T.A., Ali, A., et al.: Enhancing fine retinal vessel segmentation: Morphological reconstruction and double thresholds filtering strategy. PLoS ONE 18(7), e0288792 (2023). https://doi.org/10.1371/journal.pone.0288792
23. Lin, J., Zheng, J., Lin, B.: A review of deep learning for fundus image enhancement. Discov. Comput. 28, 233 (2025). https://doi.org/10.1007/s10791-025-09761-5
24. Amarnath, R.: Effect of Input Resolution on Retinal Vessel Segmentation Performance: An Empirical Study Across Five Datasets. J. Imaging Inform. Med. Online first (2026). https://doi.org/10.1007/s10278-026-02135-3
