# Deliverable 4 – Evaluation Report
Required outcome measures: **explanation consistency, failure categories, user trust rating** – plus supporting model metrics. Every value is read from `results/`; seed 42 throughout.

## 1. Data and protocol
| Item | Value | Justification |
|---|---|---|
| Images | MVTec AD, 5 categories (bottle, carpet, hazelnut, metal_nut, screw) – 885 images | objects + textures + grayscale; fits free GPU budget |
| Split | train 651 (260 defective) · val 117 (88) · test 117 (86); stratified by category × defect type | MVTec's defects exist only in its test folder, so a documented re-split is needed for supervised training; no image in two splits (asserted in code) |
| Process data | simulated log (885 rows, seeded) bootstrapped from real AI4I "no failure" rows + pressure/vibration; 70 % of defects get a family-specific shift, 5 % of good items a spurious one, 1 % missing values | MVTec has no process data; simulation makes the consistency question testable while being honest |
| Real tabular check | AI4I 2020, 10 000 rows (27 contradictory labels removed), stratified 80/20 | demonstrates feature engineering on genuine sensors |
| Leakage control | preprocessing inside sklearn Pipelines fitted on train only; IDs and simulator columns excluded | |

## 2. Classification
| Model | Acc | Prec | Rec | F1 | ROC-AUC |
|---|---|---|---|---|---|
| ResNet-18 (image) | 0.949 | 0.976 | 0.953 | **0.965** | 0.982 |
| YOLOv8n-seg (image-level) | 0.923 | 1.000 | 0.895 | 0.945 | – |
| Combined rule (classifier OR YOLO) | – | – | 1.000 (0 false acceptances) | – | – |
| XGBoost, simulated process log | 0.641 | 0.844 | 0.628 | 0.720 | 0.720 |
| Random Forest, AI4I 2020 (real) | 0.994 | 0.935 | 0.879 | **0.906** | 0.990 |

## 3. Segmentation and YOLO vs SAM (86 defective test images)
| | IoU | Dice | ms/img |
|---|---|---|---|
| YOLOv8n-seg | 0.669 | 0.753 | ≈17.5 |
| SAM (YOLO box) | 0.580 | 0.675 | ≈504 |
| SAM (GT box, oracle) | 0.661 | 0.767 | ≈467 |
YOLO mask mAP50 0.744, mAP50-95 0.429. Weakest category: screw (IoU 0.51, recall 0.71).

## 4. Grad-CAM defect-attention analysis
Mean attention inside defect 14.6 % (median 10.4 %) vs 4.6 % defect area (lift 5.3×); pointing game 53.5 %. Screw: 0.8 % / 4 % → shortcut learning. 5 images clearly on-defect (≥ 40 %), 49 flagged background-biased (< 15 % while correctly predicted defective).

## 5. Explanation consistency (primary outcome)
Rules (`src/explain/consistency.py`, thresholds in config, set before testing):
- Image = DEFECT if P ≥ 0.65 **and** YOLO region present **and** ≥ 30 % of Grad-CAM energy lies on that region; NORMAL if P ≤ 0.35 and no region; else UNSURE.
- Process = DEFECT if P ≥ 0.65 and the top SHAP feature and the top LIME feature both push toward defect; NORMAL if P ≤ 0.35; else UNSURE.
- AGREEMENT / CONFLICT when both decisive; otherwise INCONCLUSIVE.

| Outcome | Count | % of 117 |
|---|---|---|
| Agreement | 26 | 22.2 % |
| Conflict | 8 | 6.8 % |
| Inconclusive | 83 | 70.9 % |
| **Explanation Consistency = 26 / 34** | | **76.5 %** |

- All 26 agreements are correct w.r.t. ground truth.
- 4 of 5 "image defect / process normal" conflicts are simulated process-silent defects → conflicts flag genuinely unexplained defects; 3 "image normal / process defect" conflicts are process-model false alarms.
- Inconclusive is dominated by "Grad-CAM not on YOLO region" (54 images): the two **image** explanations disagree with each other before the process view is even considered.
- Sensitivity to the CAM-on-segment threshold (reported, not used for selection):

| threshold | 0.0 | 0.1 | 0.2 | **0.3** | 0.4 |
|---|---|---|---|---|---|
| comparable cases | 82 | 61 | 54 | 34 | 27 |
| consistency % | 67.1 | 68.9 | 72.2 | **76.5** | 81.5 |
Stricter evidence requirements → fewer but more consistent decisions.
- Agreement is co-occurrence between two models; with simulated logs it is **not** causal evidence.

## 6. Failure categories (see `02_FAILURE_TAXONOMY.md`)
Primary counts on 117: Background Bias 42 · Uncertain Explanation 31 · Missed Defect 9 · Explanation Conflict 8 · False Rejection 2 · Poor Segmentation 0 (3 as secondary) · False Acceptance 0. Clean: 25.

## 7. User trust rating
Instrument and analysis implemented (dashboard page + `src/eval/trust_survey.py`, template in `USER_TRUST_SURVEY.md`). **No responses have been collected at the time of writing; no values are reported.** Fill this section from `results/survey/survey_summary.json`.

## 8. Design choices – short justification
| Choice | Reason |
|---|---|
| YOLOv8n-seg, 640 px, 80 epochs | smallest seg model that runs in real time; trained in 0.28 h on a free T4 |
| One class "defect" | defect types are too few per type for per-class detection |
| ResNet-18 + Grad-CAM on layer4 | standard, well-understood CAM target |
| Inside-share, lift, pointing game | quantify "defect vs background" instead of eyeballing heat-maps |
| RF + XGBoost, best by test F1 | strong tabular baselines; exact TreeSHAP |
| Permutation importance on raw columns | model-agnostic check of SHAP ranking |
| LIME on every test row | local explanation consumed by consistency rule |
| Rule-based consistency | transparent and auditable, thresholds in config |
| MLflow (local file store) | experiment tracking without a server |
