# Quality-Aware Selection of Classical Image Enhancement Techniques for Retinal Vessel Segmentation in Fundus Images

**Abstract.** A photograph that is difficult to segment may still benefit most from the same enhancement as an easier photograph. We tested whether measurements of local contrast and uneven illumination could guide a choice among an unchanged green channel, global histogram equalization (HE) and contrast-limited adaptive histogram equalization (CLAHE). We held a morphological vessel extractor constant and estimated selector thresholds in five image-level folds on 20 STARE photographs. Against the primary manual masks, fixed CLAHE achieved mean F1 of 0.7213 and the selector achieved 0.6993. The selector reproduced CLAHE on 15 photographs and produced lower vessel overlap on all five departures. Even choosing the best branch retrospectively for each photograph yielded only 0.7240. A second observer’s masks preserved the direction of the comparison. Under simulated contrast loss, the rule increasingly chose HE and the gap widened. These exploratory results identify a practical limit on the benefit of switching among these three operations for this extractor and sample.

**Keywords.** Fundus photography, retinal vessels, mathematical morphology, contrast enhancement, image quality

## 1 Introduction

Vascular measurements depend on which pixels survive segmentation. Loss of a narrow branch changes estimated vessel area even if most background pixels remain correctly classified. A fundus quality score can help identify difficult images [1]. A more demanding use of that score is to decide which operation will preserve the branches in an individual image.

We ask whether choosing an enhancement from pre-processing measurements improves image-level F1 over applying a single method throughout. Two quantities separate failure of the decision rule from failure of the available options. The first is the observed paired gain over the strongest fixed method. The second is the maximum gain available if the best method for each image were known. We estimate both and examine how blur, contrast loss and shading affect the decision and the resulting vessel area fraction.

## 2 Related work

### 2.1 Quality assessment and downstream reliability

Quality criteria depend on the intended task. Fundus grading for diabetic retinopathy [1] and combinations of image statistics [16] motivate measuring visibility and contrast. Deciding whether to change an enhancement requires an additional observation. The alternative must recover vessels missed by the default method without adding too many false positives.

AutoMorph links quality assessment, segmentation and vascular measurements [2]. Giesser et al. [3] compared repeated acquisitions across 76 outputs. Despite high segmentation accuracy between visits, intraclass correlations ranged from 0.31 to 0.99 across measurements. This motivates tracking vessel area alongside overlap here. Perturbing one photograph isolates sensitivity to a known transformation. Repeatability across visits remains a separate question.

### 2.2 Enhancement and vessel extraction

Global HE applies a single mapping. Adaptive equalization uses neighbourhood histograms [18], and CLAHE limits amplification by clipping their counts [5]. Recent retinal work modifies which neighbours contribute [19]. Our rule chooses among complete operations before vessel extraction. A single choice may suit a uniformly dim image yet fail when shading covers only part of the retina.

Earlier vessel detectors exploited oriented profiles [6,7], multiscale Hessian responses [9] and supervised classification of Gabor features [8]. Fraz et al. [15] review these families. More recent classical methods differ in how they preserve weak branches. Abdushkour et al. [22] combine reconstruction and two thresholds. Ghislain et al. [10] integrate curvelets with CLAHE and morphology. Their downstream decisions also change, which complicates attribution of improvements to preprocessing alone.

**Table 1.** Studies most closely related to the experimental choices.

|Study|Comparison or endpoint|Implication here|
|---|---|---|
|Owler and Rockett [4]|Bias correction and CLAHE with a modified U-Net|Report sensitivity alongside overlap|
|Abdushkour et al. [22]|Fine branches on STARE and DRIVE|Inspect weak connected structures|
|Ghislain et al. [10]|Curvelets, morphology and Otsu on two datasets|Hold the extractor fixed across inputs|
|Lin et al. [23]|Segmentation after restoring degraded DRIVE images|Measure the downstream cost of each decision|
|Amarnath [24]|Sensitivity by vessel width and scale on five datasets|Document resolution and kernel sizes|

### 2.3 What previous comparisons leave open

Owler and Rockett [4] found that sensitivity responded to preprocessing more clearly than several other outcomes. Li et al. [12] used frequency information to learn structural representations from degraded fundus photographs. Lin et al. [23] also evaluated restoration through a downstream U-Net [11]. These studies establish precedent for assessing enhancement through segmentation. They motivate a narrower question for a fixed classical pipeline. How much overlap could any choice among these three branches recover, and how much of that gain does the rule capture?

Galdran et al. [21] highlight the value of simple baselines and cross-dataset evaluation. Kovács and Fazekas [20] document inconsistencies in DRIVE evaluations. Accordingly, we compare methods on identical retinal pixels and distinguish published results from paired observations. No learned component enters our pipeline.

## 3 Proposed methodology

### 3.1 Field extraction and quality measurements

We smoothed the red channel with a Gaussian of standard deviation 2 pixels and thresholded it above the larger of 12 and half the Otsu threshold, rounded down. A 9-pixel opening, largest-component selection, hole filling and 9-pixel closing defined the retinal field. Erosion by 6 pixels defined the valid evaluation region. We computed quality measures before enhancement from OpenCV RGB-to-gray luminance. We used the original field for every variant of a photograph.

**Table 2.** Image descriptors and their interpretation. Normalized gray values range from 0 to 1.

|Descriptor|Measurement|Interpretive limit|
|---|---|---|
|RMS contrast|SD of normalized field intensities|Shading inflates spread|
|Local contrast C|Mean SD in fully valid 9 × 9 windows|Texture contributes|
|Spatial variation L|SD of valid means in a 4 × 4 grid, retaining tiles at least half valid|Anatomy affects tile means|
|Entropy|256-bin histogram entropy in bits|Ignores spatial order|
|Sharpness|Variance of 8-bit image Laplacian responses|Noise adds high frequencies|
|Edge density|Fraction of interior pixels marked by Canny|Thresholds vary by image|
|Noise estimate|Scaled absolute high-pass response [17]|Fine lines contribute|

### 3.2 Four enhancement conditions

The three fixed branches passed the green channel unchanged, applied HE using the cumulative distribution inside the valid field, or applied OpenCV CLAHE with an 8 × 8 tile grid and clip limit 2.0. HE set exterior pixels to zero. CLAHE used the full rectangular grid, so the surround could affect peripheral tiles. The same valid pixels entered all scores.

The fourth branch used the following ordered rule. Thresholds were the development median of L and lower and upper quartiles of C. These relative cutoffs operationalize a hypothesis about contrast, without assigning a clinical grade.

1. If L exceeds its median, choose CLAHE to accommodate spatial differences.
2. Otherwise, if C reaches the upper quartile, preserve the green channel to avoid amplifying existing contrast.
3. Otherwise, if C is at or below the lower quartile, use HE to expand a narrow intensity distribution across a relatively uniform field.
4. Use CLAHE for the remaining images.

Low local contrast can coexist with a broad global histogram. Step 3 therefore makes a testable assumption about the usefulness of a single global mapping. None of the other five descriptors enters this decision.

### 3.3 Common vessel extractor

After Gaussian smoothing with standard deviation 1 pixel, we subtracted the smoothed input from its morphological closing at elliptical kernel diameters 7, 11 and 15 pixels. Averaging these black-hat responses emphasizes dark structures at several widths. We set the exterior response to zero, scaled by the valid peak to 8 bits, retained pixels above an image-specific Otsu threshold [14] and removed connected components smaller than 60 pixels. Every branch used the same procedure.

## 4 Experimental setup

### 4.1 Images and validation

We used the 20 STARE photographs with manual vessel annotations [7] at 700 × 605 pixels, using AH as the primary reference. A post hoc sensitivity analysis rescored the same original photographs against VK. No manual mask entered field extraction or branch selection. Prior project work used these photographs to choose extractor settings. The present evaluation holds out images for selector calibration only and remains exploratory.

We shuffled sorted identifiers with NumPy’s default generator and seed 20261217. Each of five folds held out four originals and all their variants. The other 16 originals supplied the three thresholds. CLAHE also had the highest mean development F1 in every fold. The 80 original-image evaluations form the primary experiment. We used Python 3.13.7, OpenCV 5.0.0 and NumPy 2.5.2.

For each photograph we generated six separate variants. Gaussian blur used standard deviations of 1 and 2.5 pixels. Contrast gains of 0.7 and 0.4 scaled each channel about its valid median. Linear horizontal shading reduced transmission from 1 at the left edge to 0.60 or 0.25 at the right. We recomputed the selection for each variant with the original fold thresholds. These 480 additional evaluations measure responses to controlled changes in the same photographs.

### 4.2 Outcomes and analysis

For each image we counted true and false positives (TP, FP) and true and false negatives (TN, FN) inside the valid region. Precision measures the fraction of predicted vessel pixels confirmed by the mask. Sensitivity measures the fraction of annotated vessels recovered. Specificity measures the correctly rejected background fraction. Accuracy pools both classes and can be dominated by background.

F1 = Dice = 2TP / (2TP + FP + FN). IoU = TP / (TP + FP + FN).

F1 and intersection over union (IoU) measure overlap without rewarding true negatives. ROC area (AUC) measures ranking by the continuous black-hat response before thresholding. It cannot describe connectivity or the final operating threshold. Vessel density is the predicted vessel fraction within the valid region.

We averaged scores equally across images and report sample standard deviations (SD). For each image i, ΔF1(i) equals selector F1 minus fixed-method F1. We resampled 20 paired image rows with replacement 10,000 times for percentile intervals on mean differences. A two-sided exact sign test assessed whether either direction was more frequent among non-ties, with Holm adjustment across three comparisons. This test ignores magnitude. Its null assumes independent, equally likely signs. Overlapping development sets and uncertain patient independence limit inference. Intervals condition on the observed predictions and omit recalibration uncertainty. Spearman correlations and subgroup summaries are descriptive.

## 5 Results and discussion

### 5.1 Comparison on original photographs

**Table 3.** Image means against AH. Sens. denotes sensitivity and Spec. denotes specificity.

|Method|F1 ± SD|IoU|Precision|Sens.|Spec.|Accuracy|AUC|
|---|---|---|---|---|---|---|---|
|None|0.6911 ± 0.0810|0.5336|0.8377|0.5970|0.9862|0.9454|0.9535|
|HE|0.6285 ± 0.0613|0.4610|0.8013|0.5225|0.9847|0.9361|0.9162|
|CLAHE|0.7213 ± 0.0645|0.5678|0.7931|0.6715|0.9790|0.9465|0.9545|
|Selector|0.6993 ± 0.0827|0.5434|0.7975|0.6352|0.9806|0.9444|0.9480|

CLAHE recovered the largest fraction of reference vessels. Leaving the channel unchanged gave the highest precision. The selector had greater between-image dispersion than CLAHE. Its small precision gain of 0.0044 coincided with a sensitivity loss of 0.0363.

**Table 4.** Selector minus fixed method. Counts give wins, ties and losses in that order.

|Comparator|Mean ΔF1|95% bootstrap interval|W / T / L|Sign p|Holm p|
|---|---|---|---|---|---|
|None|+0.0081|−0.0184 to +0.0331|12 / 2 / 6|0.2379|0.2379|
|HE|+0.0708|+0.0465 to +0.0963|16 / 3 / 1|0.0003|0.0008|
|CLAHE|−0.0220|−0.0449 to −0.0038|0 / 15 / 5|0.0625|0.1250|

Only five images inform the sign comparison with CLAHE. Even five losses yield a two-sided unadjusted probability of 2/32. The empirical bootstrap samples losses and zeros only, explaining why its interval for the mean excludes zero. Neither analysis supports selector superiority. With VK masks, mean F1 was 0.6429 for CLAHE and 0.6185 for the selector. The comparison depends in magnitude on how vessels are annotated.

Relative to unchanged green, CLAHE increased mean sensitivity by 0.0745 and reduced precision by 0.0446. The sensitivity change is consistent with the importance of this endpoint in [4]. For context, Ghislain et al. [10] reported STARE sensitivity of 0.7028, specificity of 0.9755 and accuracy of 0.9507. Our fixed CLAHE values were 0.6715, 0.9790 and 0.9465. Their response and cleanup differ from ours. Without identical observer masks, field boundaries and averaging, the published means cannot establish a ranking or a paired effect [20].

### 5.2 How much could a perfect choice gain?

Fixed CLAHE led on 17 originals. The unchanged channel led on im0003, im0077 and im0082. HE never led on the originals. Taking the largest observed F1 for each image yielded 0.7240, only 0.0027 above fixed CLAHE. This retrospective ceiling requires the reference masks and applies only to these three outputs on this sample. The selector missed all three opportunities. Even a perfect decision rule restricted to these choices would have little room to improve the mean.

![Figure 1](figures/paired.png)

**Fig. 1.** Local contrast and selector F1 by chosen branch (left). The paired difference from CLAHE is zero on 15 originals and negative on five (right).

### 5.3 Image characteristics and failed decisions

Laplacian variance and local contrast correlated with CLAHE F1 (Spearman ρ = 0.714 and 0.638). Their correlations with ΔF1 were 0.200 and 0.138. Global RMS contrast had little association with CLAHE F1 (ρ = −0.020). Sharpness may flag difficult photographs, yet these observations give little guidance about when to switch. Fifteen tied differences also limit the rank analysis.

The ten high-variation fields and five intermediate cases retained CLAHE. In two high-contrast cases bypassing enhancement cost 0.0356 F1 on average. The three low-contrast HE choices cost 0.1233 on average. All three occurred in fold 1, so the group result is particularly sensitive to the split.

![Figure 2](figures/case.png)

**Fig. 2.** Largest observed loss, im0239. Corresponding crops show the source, green channel and enhanced inputs above the reference and predicted masks. Scores refer to the entire valid field. HE was the selector output.

For im0239, local contrast was 0.013273, just below the fold cutoff of 0.013294. HE recovered only 46.28% of reference vessel pixels. The visible contrast around larger structures in Fig. 2 coexists with missing branches. A difference of roughly 0.000021 in the descriptor separated this choice from the default branch. The case illustrates the risk of a hard decision near a quartile.

### 5.4 Controlled degradation

**Table 5.** Mean F1 for mild and strong perturbations. Counts show how many of 20 photographs were routed to HE at each level.

|Perturbation|CLAHE mild / strong|Selector mild / strong|HE count mild / strong|
|---|---|---|---|
|Blur|0.7099 / 0.6468|0.6889 / 0.5997|4 / 10|
|Contrast loss|0.7192 / 0.7082|0.6633 / 0.6344|12 / 20|
|Shading|0.7126 / 0.6811|0.7126 / 0.6811|0 / 0|

Under strong contrast compression every photograph entered the HE branch. The selector lost 0.0738 F1 relative to CLAHE. Compressing gray levels reduces both local contrast and variation across tiles, encouraging the rule to interpret a deliberately degraded photograph as uniformly illuminated. Under shading every decision retained CLAHE, yet mean vessel density fell from 8.93% on originals to 7.68% under strong shading. Because the geometry was unchanged, this difference reflects measurement sensitivity to illumination.

### 5.5 Comparison across observers and perturbations

We extended the retrospective calculation to each condition separately after observing the primary outcomes. Table 6 reports the average of the three-branch maximum for each image. W, T and L compare selector F1 with CLAHE. All rows reuse the same 20 photographs.

**Table 6.** Post hoc comparisons on originals and strong perturbations. AH is the reference unless VK is indicated.

|Condition|CLAHE / selector F1|Mean maximum F1|W / T / L|
|---|---|---|---|
|Original AH|0.7213 / 0.6993|0.7240|0 / 15 / 5|
|Original VK|0.6429 / 0.6185|0.6453|0 / 15 / 5|
|Blur|0.6468 / 0.5997|0.6487|0 / 10 / 10|
|Contrast loss|0.7082 / 0.6344|0.7112|2 / 0 / 18|
|Shading|0.6811 / 0.6811|0.6817|0 / 20 / 0|

Changing the observer altered the absolute overlap more than the available gain. CLAHE led on 19 originals against VK and 17 against AH. Under strong contrast loss, HE improved on CLAHE twice, yet the rule chose it for every photograph. In this setting the failure came from applying a helpful operation too broadly. Across all six simulated settings the available mean gain ranged from 0.0005 to 0.0040. This calculation uses reference labels and cannot guide deployment directly.

### 5.6 Limits and next experiment

The sample is small, and previous access to STARE influenced the fixed pipeline. Full-grid CLAHE and masked HE differ in boundary handling. Synthetic variants preserve alignment but cannot represent the full range of camera artefacts. Observer disagreement and scale-dependent filters further restrict transfer. No disease classification, clinical gradability or referral decision was evaluated.

A useful follow-up would freeze the rule and scale policy before testing on a separate annotated source such as FIVES [13]. Measure the available improvement there before redesigning thresholds. If it remains small, evaluate a genuinely different response operator, such as multiscale Hessian filtering [9], and measure thin-branch recovery and false positives separately. Amarnath [24] found that resizing could affect thin-vessel detection even when aggregate Dice changed little. Estimating reference widths at native resolution and comparing recovery before and after component removal would help distinguish loss from resizing, filtering and cleanup.

## 6 Conclusion

For this morphological pipeline, fixed CLAHE gave the best mean vessel overlap. Quality descriptors helped explain differences in segmentation difficulty, but the proposed switches reduced overlap in every changed case. The retrospective bound provides a simple check for future studies. Quantify what alternative branches can add before investing in a more elaborate selection rule.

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
