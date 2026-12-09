# Run & Deploy Guide (step by step)

## A. Run the dashboard on your Mac
**Use Python 3.12.** Python 3.13+/3.15 has no ready-made builds of scikit-learn/PyTorch yet, so pip tries to compile them and fails (`metadata-generation-failed … scipy`).
```bash
brew install python@3.12                       # once
cd ~/Downloads/Feature_Enginnering_MLOps
rm -rf .venv                                   # remove the old 3.15 environment
/opt/homebrew/bin/python3.12 -m venv .venv
source .venv/bin/activate
python --version                               # must say 3.12.x
pip install --upgrade pip
pip install -r requirements.txt                # includes CPU PyTorch + Ultralytics (~1 GB, 5–10 min)
streamlit run app/streamlit_app.py
```
Browser opens at http://localhost:8501. All 9 pages work, including **Image Inspection → Upload a new image** (live YOLO segmentation + classifier + Grad-CAM, ≈0.5 s/image on CPU).
Next time only: `cd ~/Downloads/Feature_Enginnering_MLOps && source .venv/bin/activate && streamlit run app/streamlit_app.py`

## B. Deploy online for free (Streamlit Community Cloud)
1. Go to **https://share.streamlit.io** and sign in with GitHub (account PremThakareitm).
2. Click **Create app → Deploy a public app from GitHub**.
3. Repository: `PremThakareitm/Feature-Enginnering-and-MLOps-Applied-Data-Science-and-Emerging-Technology-` · Branch: `main` · Main file path: `app/streamlit_app.py`.
4. **Advanced settings → Python version 3.11**.
5. Click **Deploy**. First build takes ~5–10 minutes (CPU PyTorch). Live app: **https://featureenginnering.streamlit.app/**
6. After every `git push` the app redeploys automatically. If it does not, open the app → **Manage app → ⋮ → Reboot app**. Python version is changed in **⋮ → Settings** (choose 3.12; if not offered, delete and re-deploy the app with 3.12).

Notes: `requirements.txt` installs CPU-only PyTorch (via the PyTorch CPU index) and `packages.txt` installs the system libraries OpenCV needs, so live upload inference works online too. Survey responses on the cloud are lost when the app restarts – collect the survey from a local run, or download the CSV after each session.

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

## E. Troubleshooting
| Problem | Fix |
|---|---|
| `metadata-generation-failed … scipy` / sklearn build error | your Python is too new (3.15) – recreate the venv with Python 3.12 (section A) |
| `zsh: command not found: streamlit` | install failed or venv not active – `source .venv/bin/activate`, then `pip install -r requirements.txt` |
| `ModuleNotFoundError` | activate the venv, re-run `pip install -r requirements.txt` |
| Cloud: `libGL.so.1` missing | make sure `packages.txt` is in the repo root and reboot the app |
| SHAP error `could not convert string to float: '[5E-1]'` | you have xgboost 3.x – `pip install xgboost==2.1.4` |
| YOLO `np.trapz` error | `pip install -U ultralytics` (≥ 8.4) |
| Colab "Cannot connect to GPU backend" | free quota used – wait ~24 h or use another Google account |
| Port 8501 busy | `streamlit run app/streamlit_app.py --server.port 8502` |
