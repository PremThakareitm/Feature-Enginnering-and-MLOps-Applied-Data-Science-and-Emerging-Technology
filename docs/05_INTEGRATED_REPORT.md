# ExplainInspect AI: Explainable Defect Inspection for Audit
*B.Tech CSE Semester VII – Case Study 37 – Feature Engineering & MLOps · Applied Data Science & Emerging Technologies*

**Name:** Prem Thakare  **Roll No:** 150096723002  
**Live app:** https://featureenginnering.streamlit.app/  **Code:** https://github.com/PremThakareitm/Feature-Enginnering-and-MLOps-Applied-Data-Science-and-Emerging-Technology-

## Abstract
Manufacturing auditors will not accept a rejection that comes only as a score. This project builds ExplainInspect AI, which pairs explanations of image decisions (YOLOv8 instance segmentation, Segment Anything, Grad-CAM) with explanations of a process-parameter model (SHAP, LIME, permutation importance). A rule-based engine checks whether the two explanations agree, and every error is placed in a failure taxonomy. On 117 held-out MVTec AD images, the ResNet-18 classifier reaches F1 0.965 and YOLOv8n-seg reaches image-level F1 0.945 with mean mask IoU 0.669, and the combined decision rule lets no defective item through. Grad-CAM shows that only 14.6 % of the classifier's attention falls inside the defect (5.3 times chance). For screws this drops to 0.8 %, which points to shortcut learning. Explanation consistency between image and simulated process evidence is 76.5 %, with all agreements correct; conflicts mostly flag defects that left no process trace. Results are served in an eight-page Streamlit audit dashboard.

## 1. Introduction
Automated visual inspection is accurate on benchmarks, but in regulated manufacturing a rejected batch has to be justified to auditors and customers. Accuracy alone hides two risks. A model can be right for the wrong reason, for example by reacting to background or object position instead of the defect (shortcut learning). Image and process evidence can also disagree, and that disagreement is itself a signal that needs human attention. This project treats explanation as a measurable output, not a picture to admire.

## 2. Problem statement
Pair Grad-CAM on image decisions with SHAP/LIME on a process-parameter model, categorise failure cases, and check whether the two explanations agree. The system must answer two questions with evidence: (i) does the model attend to the defect or to the background? and (ii) do image and tabular explanations conflict? Results are reported as explanation consistency, failure categories and user trust rating.

## 3. Datasets
**MVTec AD (real).** Fifteen industrial categories with pixel-level defect masks (CC BY-NC-SA 4.0). We inspected all 6,612 PNG files and found none corrupt, no exact duplicates, and a mask for every defective image. Five categories were used: bottle, carpet, hazelnut, metal_nut and screw. They cover objects, a texture and a grayscale part, and fit a free-GPU budget. Defective images exist only in MVTec's test folder, so we built a documented, stratified re-split (by category and defect type): 651 training, 117 validation and 117 test images. The test split has 86 defective and 31 normal images.
**AI4I 2020 (real, unpaired).** 10,000 machine records (temperatures, speed, torque, tool wear). Positives make up 3.4 %, and 27 rows have contradictory labels, which we removed. The data has no link to any image, so it is used only to demonstrate feature engineering and explainability on genuine sensor data.
**Simulated process log.** MVTec has no process data, so we generated one record per image with a fixed seed. Baseline values are bootstrapped from real AI4I "no failure" rows, with pressure and vibration added. For 70 % of defective images, the parameters tied to the defect family (mechanical, surface, contamination or thermal/visual) are shifted. The other 30 % stay "process-silent", 5 % of good images get a spurious excursion, and 1 % of values are left missing. Every row is flagged `is_simulated`.

## 4. Methodology
**Segmentation.** Masks were converted into YOLO polygons, one per connected component. YOLOv8n-seg (pretrained on COCO) was fine-tuned for 80 epochs at 640 px. SAM ViT-B was prompted (a) with YOLO's boxes, which is the deployable setting, and (b) with ground-truth boxes, which gives an oracle upper bound. Both were scored with IoU and Dice against the true masks.
**Classification and Grad-CAM.** A ResNet-18 classifier was fine-tuned for 15 epochs with the checkpoint chosen by validation F1. Grad-CAM was computed on `layer4` for the "defective" class. We measure the *inside-share* (CAM energy inside the true mask), *lift* (inside-share ÷ defect area) and the *pointing game* (whether the CAM peak lies on the defect).
**Feature engineering and tabular ML.** We engineered temperature difference, mechanical power and wear×torque. Median imputation, scaling and one-hot encoding sit inside a scikit-learn Pipeline fitted only on training data. Random Forest and XGBoost were trained with class weighting. Permutation importance (F1 drop on test), TreeSHAP summary and waterfall plots, and LIME were computed for every test row.
**Explanation consistency engine.** The engine uses only information available at inference time. The image verdict is DEFECT when the classifier is confident, YOLO finds a region and at least 30 % of Grad-CAM energy lies on that region. In other words, the three image signals must point to the same place. The process verdict is DEFECT when the process probability is at least 0.65 and the top SHAP and top LIME features both push towards a defect. Two decisive, matching verdicts give AGREEMENT, two decisive, opposite verdicts give CONFLICT, and anything else is INCONCLUSIVE. Consistency is agreed ÷ comparable cases. Thresholds were fixed in the config before testing.
**Failure taxonomy.** There are seven rule-based categories (background bias, missed defect, false rejection, false acceptance, poor segmentation, explanation conflict, uncertain explanation). Each case records its YOLO, SAM, Grad-CAM, SHAP and LIME evidence, a probable reason and a corrective action.

## 5. Implementation
Python 3; PyTorch, Ultralytics 8.4, segment-anything, pytorch-grad-cam, scikit-learn, XGBoost, SHAP, LIME, OpenCV, MLflow and Streamlit. All paths, seeds and thresholds live in `configs/config.yaml`. GPU stages ran on a Google Colab T4 (YOLO training took 0.28 h), and tabular, consistency and dashboard stages run locally. Models are saved (YOLO 7 MB, ResNet-18, joblib pipelines) and the dashboard only loads artefacts; it never retrains. Tabular runs are tracked in MLflow. Engineering problems met along the way, and how they were resolved, are recorded in `docs/COLAB.md`: a dead dataset URL, library incompatibilities with NumPy 2 and XGBoost 3, and a GPU quota limit.

## 6. Experimental results
| Component | Test result |
|---|---|
| ResNet-18 classifier | Acc 0.949 · F1 0.965 · ROC-AUC 0.982 |
| YOLOv8n-seg | P 1.00 · R 0.895 · F1 0.945 · mask mAP50 0.744 · IoU 0.669 · ≈17 ms |
| SAM (YOLO box / GT box) | IoU 0.580 / 0.661 · Dice 0.675 / 0.767 · ≈500 ms |
| Combined reject rule | 0 false acceptances · 2 false rejections |
| Process XGBoost (simulated) | F1 0.720 · ROC-AUC 0.720 |
| AI4I Random Forest (real) | F1 0.906 · ROC-AUC 0.990 |
YOLO is both more accurate and about 29 times faster than SAM in the deployable setting. SAM helps only when given perfect boxes, and then only for some categories (hazelnut, metal_nut, screw). On AI4I, three of the five most important features are engineered ones, and they match the dataset's documented failure physics. On the simulated log, SHAP and permutation importance recover the planted parameters (vibration, temperature difference, tool wear), which confirms the explainers behave as intended.
**Defect or background?** Mean inside-share is 14.6 % against a 4.6 % defect area, and the pointing game succeeds 53.5 % of the time. Metal_nut (30 %) and bottle (25 %) are best. Screw (0.8 %, pointing 4 %) is classified correctly while the model is almost never looking at the defect, which is clear evidence of shortcut learning.

**Live validation.** Uploading a non-MVTec object exposed two problems. An out-of-scope gate based on generic ImageNet embeddings, with its threshold set on validation data, now flags all 200 images from ten unseen product types (AUROC 1.00). Testing 200 unseen good parts showed that the "classifier OR YOLO" rule rejected 32 of 40 good screws. Retraining the classifier with 920 extra good images did not help, so the live rule now marks a part DEFECTIVE only when YOLO can locate a defect, and sends classifier-only suspicions to human review. False rejections fell from 17.5 % to 1.5 %, and still no defective test part is auto-accepted.

Because the gate then refused most web photos, products outside the training set are now screened by a zero-shot CLIP model (prompt ensembles plus a sliding-window heat-map). Its threshold was calibrated on 10 unseen MVTec categories. On 58 visually verified web photos it reached AUROC 0.87, rejected none of the 27 normal items and caught 18 of 31 defective ones.

## 7. Explanation consistency
There are 26 agreements, 8 conflicts and 83 inconclusive cases, giving **76.5 % consistency**. All 26 agreements are correct. Four of the five "image defect, process normal" conflicts are simulated process-silent defects, so the conflict correctly exposes defects that the process log cannot explain. The other three conflicts are process-model false alarms on good parts. Inconclusive cases are mostly caused by Grad-CAM falling outside the YOLO region, meaning the two image explanations already disagree with each other. A sensitivity table shows consistency rising from 67 % to 82 % as the evidence requirement tightens, while coverage falls. That trade-off is reported rather than tuned away.

## 8. Failure analysis
Of the 117 test images, 92 carry at least one failure label. Primary categories: background bias 42, uncertain explanation 31, missed defect 9 (seven of them screws), explanation conflict 8, false rejection 2, false acceptance 0. The corrective actions follow from the evidence: more and higher-resolution screw data, background randomisation or attention-guided training to remove shortcuts, threshold calibration on validation, and mandatory human review of conflicts.

## 9. Limitations
1. The process logs are simulated, so agreement between image and process explanations shows that the method works, not that any parameter physically causes a defect.
2. SAM and the CNNs need a GPU for training and fast inference. SAM costs about 500 ms per image even on a T4, which is too slow for line speed.
3. Grad-CAM, SHAP and LIME describe model behaviour. They are post-hoc, approximate, and do not establish causation.
4. MVTec AD uses controlled lighting and five categories with small test sets (117 images), so results may not generalise to other factories, and the confidence intervals are wide.
5. Free-tier compute limited the work to small models and a single seed.

## 10. Future scope
Integrate real sensor and MES logs keyed by part ID. Deploy on factory line cameras with edge inference. Feed human auditor decisions back as labels (active learning). Add datasets such as VisA and MVTec AD 2. Monitor production with data-drift and calibration checks. Add attention-guided training to remove the screw shortcut.

## 11. Conclusion
ExplainInspect AI shows that explanation can be measured and audited, not just displayed. The system is accurate and lets no defective item through. Its explanation metrics also reveal what accuracy hides: the classifier is often right for the wrong reason, especially on screws, and photo and process evidence sometimes disagree. For an auditor, the useful output is not a single score but an evidence pack that says when to trust the decision, when to hold the item and why.
