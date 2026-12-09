# Deliverable 1 – Explanation Pack
All numbers: held-out TEST split (117 MVTec AD images – 86 defective, 31 normal – from bottle, carpet, hazelnut, metal_nut, screw). Source files are named after each claim; every figure is in `results/`.

## 1. Image explanations
### 1.1 YOLOv8n-seg – *where* is the defect? (`results/yolo/yolo_metrics.json`)
| Metric | Value |
|---|---|
| Image-level precision / recall / F1 | **1.000 / 0.895 / 0.945** (TP 77, FP 0, FN 9, TN 31) |
| Mask mAP50 / mAP50-95 | 0.744 / 0.429 |
| Mean IoU / Dice on defective images | 0.669 / 0.753 |
| Inference | ≈16 ms / image (T4) |

Per category (recall · IoU): bottle 1.00 · 0.82, metal_nut 1.00 · 0.79, carpet 0.94 · 0.65, hazelnut 0.93 · 0.68, **screw 0.71 · 0.51**. Seven of the nine misses are screws (thin thread/front defects).
Evidence: `results/yolo/pred_masks/`, `results/yolo/train/` (training curves, confusion matrix).

### 1.2 SAM vs YOLO (`results/sam/sam_metrics.json`, panels in `results/sam/panels/`)
| Method (86 defective test images) | mean IoU | mean Dice | ms / image |
|---|---|---|---|
| YOLOv8n-seg | **0.669** | 0.753 | ≈17.5 |
| SAM ViT-B prompted with YOLO boxes (deployable) | 0.580 | 0.675 | ≈504 |
| SAM ViT-B prompted with ground-truth boxes (oracle) | 0.661 | **0.767** | ≈467 |

Findings: SAM is **not** a detector – it only refines what it is pointed at, so it inherits YOLO's misses (IoU 0 there). With perfect boxes it gives the best Dice and beats YOLO on hazelnut (0.75 vs 0.68), metal_nut (0.81 vs 0.79) and screw (0.60 vs 0.51) but is worse on bottle and carpet, where it tends to segment the whole object/texture patch. **Trade-off:** ~29× slower for no average gain in the deployable setting → YOLO for real-time inspection, SAM as an optional offline refiner for audit images.

### 1.3 Grad-CAM – does the classifier look at the defect? (`results/gradcam/gradcam_metrics.json`)
ResNet-18 classifier: accuracy 0.949, precision 0.976, recall 0.953, **F1 0.965**, ROC-AUC 0.982 (CM [[29,2],[4,82]]).

| Attention metric (86 defective images, vs ground-truth mask) | Value |
|---|---|
| Mean share of CAM energy inside the defect | **14.6 %** (median 10.4 %) |
| Mean defect area (what uniform attention would give) | 4.6 % |
| Lift over chance | 5.3× |
| Pointing game (CAM peak on defect) | 53.5 % |

Per category inside-share / pointing: metal_nut 30 % / 78 %, bottle 25 % / 83 %, carpet 13 % / 72 %, hazelnut 11 % / 57 %, **screw 0.8 % / 4 %**.
**Answer to "defect or background?"** – *Both, depending on product.* Attention is clearly better than chance overall, but most energy still falls outside the defect, and for screws the classifier is almost never looking at the defect while still classifying correctly → strong evidence of **shortcut learning** (likely global cues such as screw orientation/position). A correct label is therefore not a trustworthy explanation for screws.
Overlays: `results/gradcam/overlays/` (left original, right CAM, green = true defect).
Limitations: Grad-CAM uses the 10×10 last-layer grid, is post-hoc and class-discriminative only; an on-defect heat-map is evidence of focus, not proof of correct reasoning.

## 2. Process-parameter explanations
### 2.1 Real data – AI4I 2020 (not linked to images) (`results/tabular/ai4i/`)
27 rows with contradictory labels removed. Engineered features: temp_diff = process−air temperature, power = torque·ω, wear×torque.
Random Forest: accuracy 0.994, precision 0.935, recall 0.879, **F1 0.906**, ROC-AUC 0.990 (XGBoost F1 0.837, ROC-AUC 0.991).
Permutation importance (F1 drop): rotational speed 0.30, **temp_diff 0.24**, **wear×torque 0.17**, **power 0.15**, torque 0.13 – three of the top five are engineered features, matching AI4I's documented failure mechanisms (heat dissipation, overstrain, power failure). SHAP summary/waterfall and LIME plots in the same folder.

### 2.2 Simulated process log linked to images (`results/tabular/process/`)
XGBoost: accuracy 0.641, precision 0.844, recall 0.628, **F1 0.720**, ROC-AUC 0.720 (RF F1 0.681). Modest by design: 30 % of defects were simulated as process-silent.
Permutation importance: vibration, temp_diff, process temperature, tool wear, rotational speed – i.e. the parameters the simulator shifts for mechanical, thermal and surface defect families. This confirms the explainers recover the planted mechanism (a sanity check of SHAP/PI, **not** a statement about real factories).

## 3. Consistency of the two views
Explanation consistency **76.5 %** (26 agree / 34 comparable); 83 of 117 inconclusive. All 26 agreements match ground truth. See `04_EVALUATION_REPORT.md` §5.

## 3b. Live uploads – out-of-scope gate and validated decision rule
Generic ImageNet embeddings flag 200/200 unseen-product images (AUROC 1.00) and the user's screwdriver; the live rule (DEFECTIVE only with YOLO localisation, classifier-only → NEEDS REVIEW) cuts false rejection on 200 unseen good parts from 17.5 % to 1.5 % with 0 defects auto-accepted on test. Details: `04_EVALUATION_REPORT.md` §9.

## 4. Trade-offs considered
| Decision | Chosen | Alternative | Why |
|---|---|---|---|
| Segmenter | YOLOv8n-seg | larger YOLO / SAM only | real-time, 7 MB, best deployable IoU |
| SAM prompts | YOLO boxes + GT boxes | automatic mask generator | auto-SAM has no notion of "defect" |
| Classifier for CAM | ResNet-18 | ViT | CAM well-defined on CNNs, small data |
| Tabular model | RF/XGBoost by F1 | logistic regression | non-linear interactions, TreeSHAP exact |
| Offline decision rule | reject if classifier OR YOLO | AND | auditors prefer no escapes: 0 false acceptances |
| Live decision rule | YOLO → DEFECTIVE, classifier-only → NEEDS REVIEW | OR rule | OR rule rejected 17.5 % of unseen good parts (32/40 screws) |
