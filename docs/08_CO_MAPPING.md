# Course Outcome mapping – CO2 and CO5
> **Assumption notice.** The case-study PDF names CO2 and CO5 but does not define them, and the syllabus text was not available. The descriptions below are the *closest standard outcomes* for these two courses, written for mapping only. **Replace them with the exact syllabus wording before submission.**

| Subject | CO | Assumed description (replace) | Evidence in this project |
|---|---|---|---|
| Feature Engineering & MLOps | CO2 | Apply feature engineering, selection and interpretation (e.g. importance analysis) to build and evaluate ML models | engineered temp_diff, power, wear×torque (`src/tabular/train_tabular.py`); leakage-safe pipelines; permutation importance + SHAP + LIME; engineered features rank 2nd–4th on real AI4I |
| Feature Engineering & MLOps | CO5 | Deploy, track and maintain reproducible ML pipelines and communicate model behaviour to stakeholders | config-driven, seeded scripts; saved weights; MLflow tracking; requirements; Streamlit dashboard; audit reports; stakeholder summary |
| Applied Data Science & Emerging Tech | CO2 | Apply modern computer-vision / deep-learning techniques to a real-world problem | YOLOv8 instance segmentation, SAM comparison, ResNet-18 + Grad-CAM on MVTec AD |
| Applied Data Science & Emerging Tech | CO5 | Critically evaluate emerging AI technologies, including explainability, limitations and ethical / deployment constraints | defect-vs-background attention metrics, shortcut finding on screws, explanation consistency engine, failure taxonomy, limitations & future scope |
