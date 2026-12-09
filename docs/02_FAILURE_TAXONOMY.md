# Deliverable 2 – Failure-case Taxonomy
Source: `src/explain/failure_taxonomy.py` → `results/failures/failure_cases.csv` (one row per affected image, with YOLO, SAM, Grad-CAM, SHAP, LIME evidence, category, reason, action). Built only from real model outputs on the 117 test images.

**Final decision rule:** reject if classifier P(defect) ≥ 0.5 **or** YOLO finds a region.

| # | Category | Rule | Images (any) | Primary |
|---|---|---|---|---|
| 1 | Background Bias | defective, rejected, Grad-CAM share inside true defect < 0.15 | 51 | 42 |
| 2 | Missed Defect | defective, YOLO found no region | 9 | 9 |
| 3 | False Rejection | normal, rejected | 2 | 2 |
| 4 | False Acceptance | defective, accepted | **0** | 0 |
| 5 | Poor Segmentation | YOLO region IoU < 0.30 | 3 | 0 |
| 6 | Explanation Conflict | image and process verdicts decisive and opposite | 8 | 8 |
| 7 | Uncertain Explanation | at least one verdict not decisive (no other error) | 31 | 31 |
92 of 117 test images carry at least one label; 25 are clean. Priority for "primary": 4 → 2 → 3 → 1 → 5 → 6 → 7.

## Actual examples, reasons and actions
| Category | Example(s) | Evidence | Probable reason | Corrective action |
|---|---|---|---|---|
| Missed Defect | screw_test_manipulated_front_020/021/023, screw_test_thread_side_009/010, screw_test_thread_top_003/012, carpet_test_color_017, hazelnut_test_hole_015 | YOLO 0 regions; classifier still rejected (P 0.81–1.00) but Grad-CAM inside defect = 0.00 for all screws | thin, low-contrast defects; only 71 defective screw images in training | more screw annotations, tiling / higher resolution, lower YOLO conf for screws |
| Background Bias | 42 primary cases, dominated by screw (CAM inside 0.8 %) and hazelnut | correct rejection, attention outside defect | shortcut cues (orientation, global shape) | background randomisation, mask-guided/attention loss, re-audit CAM |
| False Rejection | screw_test_good_007 (P 0.83), screw_test_good_019 (P 0.58) | no YOLO region, CAM 0 on any region | normal screw variation resembles defect to classifier | more good screws; calibrate threshold on validation |
| Explanation Conflict (image defect, process normal) | bottle_test_broken_large_006, hazelnut_test_crack_006, metal_nut_test_color_010, metal_nut_test_flip_020, bottle_test_contamination_011 | strong image evidence; process P 0.09–0.28 | 4 of 5 are **process-silent** defects in the simulator – conflict correctly exposes a defect with no process trace | route to human audit; check upstream causes not logged |
| Explanation Conflict (image normal, process defect) | hazelnut_test_good_021 (P 0.89), metal_nut_test_good_001 (0.72), metal_nut_test_good_002 (0.83) | image clean; process model alarm | process-model false alarms (no simulated excursion) | recalibrate process model; treat as maintenance warning, not reject |
| Poor Segmentation | 3 images (secondary label) | YOLO region IoU < 0.30 | irregular boundary | SAM refinement / more epochs |
| Uncertain Explanation | 31 images | mostly Grad-CAM not on YOLO region | image explanations internally inconsistent | second image, human review |

## Live validation (unseen parts)
200 unused good MVTec parts through the live path: the old OR rule rejected 35 (32 screws) – a **False Rejection** pattern hidden by the small test split. Under the evidence-based rule: 3 false rejections (YOLO), 32 NEEDS REVIEW (screw classifier shortcut), 1 out-of-scope. A retrained classifier (v2) did not fix screws. See `04_EVALUATION_REPORT.md` §9.

## Decisions recorded
- Thresholds fixed in `configs/config.yaml` **before** viewing test results; not tuned on test. A sensitivity table is reported instead (`results/consistency/sensitivity_cam_threshold.csv`).
- Images can carry several categories; the primary one is used for counting so totals are not double-counted.
- "Missed Defect" (localisation) is kept separate from "False Acceptance" (shipping decision): all 9 misses were still rejected by the classifier, so the system shipped no defective item, but the audit evidence for those 9 is weak.
