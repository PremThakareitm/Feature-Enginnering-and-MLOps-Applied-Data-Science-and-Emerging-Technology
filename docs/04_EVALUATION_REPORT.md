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

## 9. Live-deployment validation (added after the dashboard went online)
**Problem found:** uploading a normal, non-MVTec object (a screwdriver) was rejected as DEFECTIVE. Testing on 200 *unseen* good MVTec parts (40/category, unused `train/good` images) with the original "classifier OR YOLO" rule gave **17.5 % false rejections – 32 of 40 good screws** (vs 2/31 on the small test split). Files: `results/ood/`.

**Fix 1 – out-of-scope gate** (`src/vision/build_ood_bank.py`, `src/inference.py`). Nearest-neighbour cosine distance of an ImageNet-pretrained YOLOv8n-cls embedding to all 651 training images; threshold = 99th percentile of **validation** distances (0.0156).
| Gate evaluation | Result |
|---|---|
| 200 images of 10 unseen MVTec categories flagged | **200 / 200** (AUROC 1.00) |
| In-scope test images wrongly flagged | 1 / 117 |
| User's screwdriver | flagged (distance 0.079 ≈ 5× threshold) |
First attempt used the fine-tuned classifier's own features: AUROC 0.91, only 35 % detected, screwdriver missed – those features only encode "defect vs normal". Reported for transparency.

**Fix 2 – classifier v2 (failed experiment, kept for the record).** Retrained ResNet-18 with +920 extra good images and rotation augmentation (`src/vision/train_classifier_v2.py`, `results/classifier_v2/metrics.json`): test F1 0.943 (v1 0.965) and **40/40** unseen good screws still rejected; even good screws *seen in training* scored mean P(defect) 0.79. Conclusion: a whole-image classifier cannot resolve screw defects at 224–320 px; v1 is kept.

**Fix 3 – evidence-based live decision rule.** DEFECTIVE only if YOLO localises a defect; classifier-only suspicion → NEEDS REVIEW (never auto-accepted); OUT OF SCOPE from the gate; otherwise NORMAL.
| Live rule | NORMAL | NEEDS REVIEW | DEFECTIVE | OUT OF SCOPE |
|---|---|---|---|---|
| 200 unseen good parts | **164 (82 %)** | 32 (16 %, all screws) | **3 (1.5 %)** | 1 |
| Test split – 31 good | 29 | 2 | 0 | 0 |
| Test split – 86 defective | **0 (no defect auto-accepted)** | 9 | 76 | 1 |
False rejection of good parts drops from 17.5 % to 1.5 % with no defective part auto-accepted. Cost: 16 % of good parts (screws) need a human look – the honest consequence of the validated screw shortcut.

## 10. General zero-shot screening for products outside the training set
**Problem found:** with the out-of-scope gate, almost every web photo (e.g. a steel water bottle – MVTec's "bottle" is a brown glass bottle shot from above) was refused as OUT OF SCOPE. That is correct for the specialist models, but unhelpful.
**Fix:** out-of-scope images are now screened by a general vision-language model (`src/general_screen.py`, CLIP ViT-B/32 OpenAI weights, not fine-tuned), WinCLIP-style: automatic product naming from a 70-word vocabulary (or the user's typed name), prompt-ensemble anomaly score ("flawless X" vs "damaged / cracked / scratched / rusty … X") and a sliding-window heat-map.
**Calibration (not on test data):** threshold 0.705 (± 0.05 uncertain band) = best balanced accuracy on 240 images of the 10 MVTec categories the specialist models never saw. Image-level AUROC there **0.63** (wood 1.00, tile 0.99, leather 0.90; pill 0.38, transistor 0.35) – subtle industrial defects are hard for zero-shot models.
**Test on real web photos** (Openverse / Wikimedia Commons, CC-licensed, 113 downloaded, 58 kept after visual verification, list in `data/web_test/labels.csv`):

| | NORMAL | UNCERTAIN | DEFECTIVE |
|---|---|---|---|
| 27 normal items (bottles, screws, nuts, carpets, mugs, phones, apple) | **24** | 3 | **0** |
| 31 defective items (broken glass/plates, cracked screens, rust, dents, rot, tears, corrosion) | 9 | 4 | **18** |
AUROC **0.87**; accuracy on decided cases 82 %. No normal web item is rejected; misses are hairline cracks and flat close-ups of broken plates, or images where the product was mis-named (typing the name helps).
**Position:** a screening aid with measured, lower accuracy – the specialist (trained) path remains the validated one; any new product line needs its own training data.
