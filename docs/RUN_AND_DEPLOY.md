# Run & Deploy Guide (step by step)

## A. Run the dashboard on your Mac (5 minutes)
```bash
# 1. get the code
git clone https://github.com/PremThakareitm/Feature-Enginnering-and-MLOps-Applied-Data-Science-and-Emerging-Technology-.git
cd Feature-Enginnering-and-MLOps-Applied-Data-Science-and-Emerging-Technology-

# 2. create a clean Python environment (Python 3.11 recommended)
python3 -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate

# 3. install dashboard requirements
pip install -r requirements.txt

# 4. start
streamlit run app/streamlit_app.py
```
Your browser opens at http://localhost:8501. All 9 pages work from the saved results in `results/` – no GPU and no dataset download needed.

**Optional – live inference on uploaded images (page "Image Inspection → Upload"):**
`pip install ultralytics` (pulls PyTorch). The page loads `results/yolo/train/weights/best.pt`. Without it, the page shows a clear message instead of failing.

## B. Deploy online for free (Streamlit Community Cloud)
1. Go to **https://share.streamlit.io** and sign in with GitHub (account PremThakareitm).
2. Click **Create app → Deploy a public app from GitHub**.
3. Repository: `PremThakareitm/Feature-Enginnering-and-MLOps-Applied-Data-Science-and-Emerging-Technology-` · Branch: `main` · Main file path: `app/streamlit_app.py`.
4. **Advanced settings → Python version 3.11**.
5. Click **Deploy**. First build takes ~3–5 minutes (it installs `requirements.txt`). You get a public link like `https://<name>.streamlit.app` – put it in your report/README.

Notes: the cloud app uses the lightweight `requirements.txt` (no PyTorch), so the upload-live-inference option shows "unavailable" online; every other page works. Survey responses on the cloud are lost when the app restarts – collect the survey from a local run, or download the CSV after each session.

## C. Reproduce everything from scratch
1. **Data**: download MVTec AD from https://www.mvtec.com/company/research/datasets/mvtec-ad (free form) and place categories in `dataset/` (same layout as the original). `predictive_maintenance.csv` (AI4I 2020) is included.
2. **Local steps** (CPU is fine):
```bash
pip install -r requirements-train.txt
python src/data/prepare_split.py
python src/data/masks_to_yolo.py
python src/data/simulate_process_logs.py
python src/tabular/train_tabular.py
```
3. **GPU steps on Google Colab** (free T4) – details in `docs/COLAB.md`:
   - Runtime → Change runtime type → **T4 GPU**.
   - Upload a zip with `data/processed/yolo` (images/labels), GT masks, `src/`, `configs/` (the repo's `colab_upload/` zip was built this way).
   - Run:
```bash
pip install -U ultralytics grad-cam git+https://github.com/facebookresearch/segment-anything.git
yolo settings mlflow=False
python src/vision/yolo_train_eval.py    --data yolo --masks masks --out results/yolo
python src/vision/gradcam_classifier.py --data yolo --masks masks --out results/gradcam
python src/vision/sam_compare.py        --data yolo --masks masks --yolo results/yolo --out results/sam
```
   - Download `results/` back into the repo.
4. **Explanation steps** (local):
```bash
python src/explain/consistency.py
python src/explain/failure_taxonomy.py
```
5. **Experiment tracking**: `MLFLOW_ALLOW_FILE_STORE=true mlflow ui --backend-store-uri mlruns` → http://localhost:5000.
6. **Trust survey analysis** (after collecting real responses): `python src/eval/trust_survey.py`.

## D. Before you submit – checklist
- [ ] Replace assumed CO2/CO5 wording in `docs/08_CO_MAPPING.md` with your syllabus text.
- [ ] Collect ≥ 8 real survey responses, run `src/eval/trust_survey.py`, paste results into `docs/04_EVALUATION_REPORT.md` §7.
- [ ] Add your name/roll number to `docs/05_INTEGRATED_REPORT.md`.
- [ ] Add the Streamlit Cloud link to README.

## E. Troubleshooting
| Problem | Fix |
|---|---|
| `ModuleNotFoundError` | activate the venv, re-run `pip install -r requirements.txt` |
| SHAP error `could not convert string to float: '[5E-1]'` | you have xgboost 3.x – `pip install xgboost==2.1.4` |
| YOLO `np.trapz` error | `pip install -U ultralytics` (≥ 8.4) |
| Colab "Cannot connect to GPU backend" | free quota used – wait ~24 h or use another Google account |
| Port 8501 busy | `streamlit run app/streamlit_app.py --server.port 8502` |
