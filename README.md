# ExplainInspect AI
**Explainable Manufacturing Defect Inspection & Audit System** – B.Tech CSE Sem VII, Case Study 37

**Prem Thakare · Roll No 150096723002** · 🌐 **Live demo: https://featureenginnering.streamlit.app/**
(Feature Engineering & MLOps · Applied Data Science & Emerging Technologies)

Auditors need reasons, not scores. This project pairs image explanations (YOLO-seg, SAM, Grad-CAM)
with process-parameter explanations (SHAP, LIME, permutation importance), checks whether the two
agree, and sorts every error into a failure taxonomy. Results are shown in a Streamlit audit dashboard.

> **Data honesty.** Images and defect masks are **real** (MVTec AD). The process log linked to each
> image is **simulated** (seeded, documented in `src/data/simulate_process_logs.py`). AI4I 2020 is real
> machine-failure data but is **not paired** with any image; it is used only to demonstrate feature
> engineering and explainability on genuine sensor data.

## Key results (held-out test split, 117 MVTec AD images)
| Component | Result |
|---|---|
| ResNet-18 classifier | F1 0.965 · ROC-AUC 0.982 |
| YOLOv8n-seg | image F1 0.945 (precision 1.00) · mask mAP50 0.744 · mean IoU 0.669 · ≈17 ms/img |
| SAM ViT-B (YOLO box / GT box) | IoU 0.580 / 0.661 · ≈500 ms/img |
| Grad-CAM attention inside defect | 14.6 % (5.3× chance) · screw 0.8 % → shortcut learning |
| Process model (simulated log) | XGBoost F1 0.720 |
| AI4I 2020 (real) | Random Forest F1 0.906 · ROC-AUC 0.990 |
| **Explanation consistency** | **76.5 %** (26 agree · 8 conflict · 83 inconclusive) |
| Live uploads (200 unseen good parts) | 82 % accepted · 16 % needs review (screws) · 1.5 % rejected · out-of-scope gate AUROC 1.00 |
| General zero-shot screening (other products) | real web photos AUROC 0.87 · 0/27 normal items rejected · 18/31 defects caught |
| Failures (primary) | background bias 42 · uncertain 31 · missed defect 9 · conflict 8 · false rejection 2 · false acceptance 0 |

## Deliverables
[Explanation Pack](docs/01_EXPLANATION_PACK.md) · [Failure Taxonomy](docs/02_FAILURE_TAXONOMY.md) · [Stakeholder Summary](docs/03_STAKEHOLDER_SUMMARY.md) · [Evaluation Report](docs/04_EVALUATION_REPORT.md) · [Integrated Report](docs/05_INTEGRATED_REPORT.md) · [Viva Q&A](docs/06_VIVA_QA.md) · [10-min presentation](docs/07_PRESENTATION_10MIN.md) · [CO mapping](docs/08_CO_MAPPING.md) · [Trust survey](docs/USER_TRUST_SURVEY.md) · [Dataset inventory](docs/DATASET_INVENTORY.md) · [Colab runbook](docs/COLAB.md) · [**Run & deploy guide**](docs/RUN_AND_DEPLOY.md)

## Notebook
`ExplainInspect_AI_Pipeline.ipynb` runs the whole pipeline end to end on CPU with saved outputs (GPU training steps shown behind `RUN_GPU_STEPS = False`, their saved results loaded).

## Repository layout
```
configs/config.yaml          all seeds, paths, thresholds
src/data/                    split, mask→YOLO polygons, simulated process log
src/vision/                  YOLO train/eval, SAM comparison, ResNet-18 + Grad-CAM
src/tabular/                 feature engineering, RF/XGBoost, permutation importance, SHAP, LIME, MLflow
src/explain/                 explanation-consistency engine, failure taxonomy
src/eval/trust_survey.py     analysis of real user-trust responses
src/inference.py             live YOLO + classifier + Grad-CAM inference for uploaded images
app/streamlit_app.py         8-page audit dashboard (reads results/ only)
results/                     metrics JSON/CSV, plots, saved models (generated)
docs/                        dataset inventory, reports, viva material
colab_upload/                zip used to run the GPU stages on Google Colab
```

## Reproduce
```bash
pip install -r requirements-train.txt   # full stack, Python 3.11/3.12 (dashboard + live inference: requirements.txt)
python src/data/prepare_split.py          # stratified split -> data/processed/split.csv
python src/data/masks_to_yolo.py          # YOLO-seg labels  -> data/processed/yolo/
python src/data/simulate_process_logs.py  # SIMULATED log    -> data/simulated/process_logs.csv
python src/tabular/train_tabular.py       # ai4i + process models, SHAP/LIME/PI, MLflow (mlruns/)
# GPU stages (Colab T4 used; see docs/COLAB.md)
python src/vision/yolo_train_eval.py   --data <yolo_dir> --masks <mask_dir> --out results/yolo
python src/vision/gradcam_classifier.py --data <yolo_dir> --masks <mask_dir> --out results/gradcam
python src/vision/sam_compare.py       --data <yolo_dir> --masks <mask_dir> --yolo results/yolo --out results/sam
python src/explain/consistency.py
python src/explain/failure_taxonomy.py
streamlit run app/streamlit_app.py
```
The dashboard never retrains; it loads saved weights/metrics and reports anything missing.
MLflow UI: `MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri mlruns`.

## Licences
MVTec AD – CC BY-NC-SA 4.0 (Bergmann et al., CVPR 2019 / IJCV 2021). Non-commercial academic use only.
