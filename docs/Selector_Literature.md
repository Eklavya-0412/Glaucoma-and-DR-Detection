# Choosing fundus preprocessing for retinal vessel extraction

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
