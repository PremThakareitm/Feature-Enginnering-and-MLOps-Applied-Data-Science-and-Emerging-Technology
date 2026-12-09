# 10-minute presentation plan (10 slides + live demo)
| Time | Slide | Content / what to show |
|---|---|---|
| 0:00–0:45 | 1 Title & problem | "Auditors need reasons, not scores" – Case Study 37 |
| 0:45–1:30 | 2 Objectives & questions | defect or background? do explanations conflict? metrics: consistency, failures, trust |
| 1:30–2:30 | 3 Data | MVTec AD (real) · AI4I (real, unpaired) · simulated log (seeded) – honesty slide; split 651/117/117 |
| 2:30–3:30 | 4 Architecture | image branch (YOLO → SAM, ResNet → Grad-CAM) + process branch (features → RF/XGB → SHAP/LIME/PI) → consistency engine → taxonomy → dashboard |
| 3:30–4:30 | 5 Feature engineering & MLOps | engineered features rank 2–4 on AI4I; pipelines, MLflow, config, saved models |
| 4:30–5:30 | 6 Vision results | YOLO F1 0.945 / IoU 0.669 vs SAM 0.580 (29× slower); classifier F1 0.965 |
| 5:30–6:30 | 7 Defect or background? | Grad-CAM 14.6 % inside (5.3× chance); screw 0.8 % → shortcut; show 2 overlays |
| 6:30–7:30 | 8 Consistency | 26 / 8 / 83 → 76.5 %; conflicts expose process-silent defects; sensitivity table |
| 7:30–9:00 | 9 Live demo | Overview → Grad-CAM (screw) → Consistency (a CONFLICT) → download Audit Report |
| 9:00–10:00 | 10 Failures, limitations, future | taxonomy bar chart; 4 limitations; future scope; CO2/CO5 mapping |
Tip: keep the dashboard open before starting; have `docs/` figures as backup screenshots.
