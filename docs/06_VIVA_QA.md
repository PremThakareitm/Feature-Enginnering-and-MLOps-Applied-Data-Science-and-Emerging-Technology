# Viva – questions and answers

**1. What problem does your project solve?** Auditors need reasons for rejections. We give every image decision a location (YOLO), an attention map (Grad-CAM) and a process explanation (SHAP/LIME), check whether they agree, and categorise failures.

**2. Why MVTec AD?** Real industrial images with pixel-level masks, so attention and segmentation can be measured against ground truth.

**3. Are the process logs real?** No. MVTec has none and AI4I is not paired with images. We simulated a seeded log, bootstrapped from real AI4I rows, with documented defect-family shifts, and flagged every row `is_simulated`. Real AI4I is used separately to show feature engineering on genuine data.

**4. Why re-split MVTec?** Its train set has only good images, so supervised models need defects from its test folder. We used a stratified 60/20/20 split by category × defect type and asserted that no image appears twice.

**5. How did you prevent data leakage?** The split was made before any training. Imputer, scaler and encoder sit inside a Pipeline fitted on train only. IDs and simulator columns are excluded. Thresholds were fixed before looking at test results.

**6. What feature engineering did you do?** temp_diff (heat dissipation), power = torque × ω (power failure) and wear × torque (overstrain). On AI4I they rank 2nd to 4th in permutation importance.

**7. Permutation importance vs SHAP?** PI measures the global drop in test F1 when a feature is shuffled; it is model-agnostic. SHAP gives additive per-prediction contributions (TreeSHAP is exact for trees). We use both because they answer different questions and cross-check each other.

**8. What does LIME add?** A local surrogate model around one prediction. The consistency rule requires SHAP and LIME to agree on the direction before calling process evidence decisive.

**9. YOLO vs SAM – which is better?** YOLO: IoU 0.669 at about 17 ms. SAM with YOLO boxes: 0.580 at about 504 ms. SAM with perfect boxes: 0.661 IoU but the best Dice (0.767). SAM is a promptable segmenter, not a detector, so it can't find what YOLO misses.

**10. How do you know whether the model looks at the defect?** We measure the inside-share of Grad-CAM energy within the ground-truth mask (14.6 %), lift over chance (5.3×) and the pointing game (53.5 %). For screws the inside-share is 0.8 % despite correct labels, which suggests shortcut learning.

**11. Does a nice heat-map prove the model is right?** No. Grad-CAM is coarse (10×10) and post-hoc; it shows correlation with the decision, not reasoning or causation.

**12. Define explanation consistency.** Agreements ÷ (agreements + conflicts) over test images where both image and process verdicts are decisive. Ours is 26/34 = 76.5 %.

**13. Why so many inconclusive cases?** 54 images have Grad-CAM attention outside YOLO's region, so the image evidence is internally inconsistent. We report that rather than loosen thresholds; a sensitivity table shows the trade-off.

**14. What do conflicts mean?** 4 of 5 "image defect / process normal" conflicts are simulated process-silent defects, i.e. a genuine unexplained defect that needs human audit. The other 3 conflicts are process-model false alarms.

**15. Does agreement prove causation?** No. With simulated logs it only shows two models co-vary. Causation needs real logs and controlled experiments.

**16. Why reject if classifier OR YOLO?** To avoid shipping defects. The result is 0 false acceptances at the cost of 2 false rejections out of 31 good parts.

**17. Biggest failure category?** Background bias (42 primary), driven by screws and hazelnuts. Fix it with background randomisation, attention-guided loss, and more and higher-resolution screw data.

**18. What MLOps practices did you use?** Config-driven, seeded scripts; saved weights; MLflow tracking; pinned requirements; a dashboard that loads artefacts and never retrains; graceful handling of missing files; documented Colab runbook.

**19. Why rule-based consistency instead of a learned one?** Auditors need transparent, reviewable logic. Every threshold lives in the config and is printed in reports.

**20. Main limitations?** Simulated process data; GPU cost of SAM and CNNs; explanations are not causal; 5 categories and 117 test images under studio lighting.

**21. Future work?** Real MES/sensor logs, edge deployment, auditor feedback loop, VisA / MVTec AD 2, drift monitoring.

**23. Your app rejected a screwdriver – why, and what did you do?** It was out of distribution: the models only know 5 products, so anything else looks abnormal. We added an out-of-scope gate (ImageNet embeddings + nearest-neighbour distance, threshold from validation) that flags 200/200 unseen-category images, and validated the live rule on 200 unseen good parts, which revealed the screw false-rejection problem (fixed with the YOLO-localisation rule + NEEDS REVIEW).

**24. Why not just retrain the classifier?** We did (v2, +920 good images, rotation augmentation); it still rejected all unseen good screws – the defects are too small for a whole-image classifier at this resolution. Negative results are reported.

**25. What happens for products you never trained on?** They go to a zero-shot CLIP screener (prompt ensembles + sliding-window heat-map), calibrated on 10 unseen MVTec categories (AUROC 0.63) and tested on 58 verified web photos (AUROC 0.87, 0 good items rejected). It is a screening aid; the trained models stay the validated path.

**22. How is user trust measured?** A 4-item, 1–5 Likert survey inside the dashboard (understandability, usefulness, confidence, reliability), analysed with mean, std and Cronbach's α. Only real responses are reported.
