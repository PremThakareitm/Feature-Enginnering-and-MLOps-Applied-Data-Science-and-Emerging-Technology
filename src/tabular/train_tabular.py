"""Stage 6 – feature engineering, RF/XGBoost, permutation importance, SHAP, LIME.

Runs on two datasets, kept strictly separate:
  ai4i    : REAL AI4I 2020 machine-failure data (no link to images)
  process : SIMULATED process log linked to MVTec image IDs (used by the
            explanation-consistency engine). Uses the SAME train/test split
            as the images (train+val -> fit, test -> evaluate).
Leakage control: identifiers and simulator ground-truth columns are dropped;
imputation and scaling are fitted inside a Pipeline on training data only.
Outputs: results/tabular/<dataset>/ (metrics.json, models, plots, per-row explanations)
"""
import json, sys, warnings
from pathlib import Path
import joblib, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, numpy as np, pandas as pd, seaborn as sns, shap
from lime.lime_tabular import LimeTabularExplainer
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBClassifier
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config, set_seed
warnings.filterwarnings("ignore")

NUM_BASE = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

def engineer(df):
    """Physically motivated features (documented in docs)."""
    df = df.copy()
    df["temp_diff [K]"] = df["Process temperature [K]"] - df["Air temperature [K]"]          # heat dissipation
    df["power [W]"] = df["Torque [Nm]"] * df["Rotational speed [rpm]"] * 2 * np.pi / 60       # mechanical power
    df["wear_x_torque"] = df["Tool wear [min]"] * df["Torque [Nm]"]                            # overstrain proxy
    return df

def load(name, cfg):
    if name == "ai4i":
        df = pd.read_csv(ROOT / cfg["ai4i_csv"], encoding="utf-8-sig")
        bad = ((df.Target == 1) & (df["Failure Type"] == "No Failure")) | ((df.Target == 0) & (df["Failure Type"] != "No Failure"))
        info = {"dropped_inconsistent_labels": int(bad.sum())}
        df = engineer(df[~bad].rename(columns={"Type": "machine_type"})); y = df.Target.values
        num = NUM_BASE + ["temp_diff [K]", "power [W]", "wear_x_torque"]
        Xtr, Xte, ytr, yte = train_test_split(df, y, test_size=0.2, stratify=y, random_state=cfg["seed"])
        ids_te = Xte["Product ID"].values
    else:
        df = engineer(pd.read_csv(ROOT / cfg["outputs"]["process_logs_csv"]))
        info = {"is_simulated": True}
        num = NUM_BASE + ["Pressure [bar]", "Vibration [mm/s]", "temp_diff [K]", "power [W]", "wear_x_torque"]
        tr, te = df[df.split != "test"], df[df.split == "test"]
        Xtr, Xte, ytr, yte, ids_te = tr, te, tr.label.values, te.label.values, te.image_id.values
    cols = num + ["machine_type"]
    return Xtr[cols], Xte[cols], ytr, yte, ids_te, num, info

def make_pre(num):
    return ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())]), num),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["machine_type"])])

def metrics(y, p, s):
    return dict(accuracy=accuracy_score(y, p), precision=precision_score(y, p, zero_division=0), recall=recall_score(y, p),
                f1=f1_score(y, p), roc_auc=roc_auc_score(y, s), confusion_matrix=confusion_matrix(y, p).tolist())

def run(name, cfg):
    out = ROOT / "results" / "tabular" / name; out.mkdir(parents=True, exist_ok=True)
    Xtr, Xte, ytr, yte, ids, num, info = load(name, cfg); seed = cfg["seed"]
    spw = (ytr == 0).sum() / max((ytr == 1).sum(), 1)
    models = {"random_forest": RandomForestClassifier(n_estimators=300, class_weight="balanced", min_samples_leaf=2, random_state=seed, n_jobs=-1),
              "xgboost": XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.9, colsample_bytree=0.9,
                                       scale_pos_weight=spw, eval_metric="logloss", random_state=seed, n_jobs=2)}
    res = {"dataset": name, **info, "n_train": len(Xtr), "n_test": len(Xte), "pos_rate_train": float(ytr.mean()), "models": {}}
    fitted = {}
    for mname, m in models.items():
        pipe = Pipeline([("pre", make_pre(num)), ("clf", m)]).fit(Xtr, ytr)
        s = pipe.predict_proba(Xte)[:, 1]; p = (s >= 0.5).astype(int)
        res["models"][mname] = metrics(yte, p, s); fitted[mname] = pipe
        joblib.dump(pipe, out / f"{mname}.joblib")
    best = max(res["models"], key=lambda k: res["models"][k]["f1"]); res["best_model"] = best; pipe = fitted[best]
    # --- permutation importance (on raw input columns, test set) ---
    pi = permutation_importance(pipe, Xte, yte, scoring="f1", n_repeats=20, random_state=seed, n_jobs=1)
    pim = pd.DataFrame({"feature": Xte.columns, "importance_mean": pi.importances_mean, "importance_std": pi.importances_std}).sort_values("importance_mean", ascending=False)
    pim.to_csv(out / "permutation_importance.csv", index=False)
    plt.figure(figsize=(7, 4)); sns.barplot(data=pim, y="feature", x="importance_mean", color="#3b6ea5"); plt.title(f"Permutation importance (F1 drop) – {name}/{best}"); plt.tight_layout(); plt.savefig(out / "permutation_importance.png", dpi=130); plt.close()
    # --- SHAP (TreeExplainer on transformed features) ---
    pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
    fn = [f.split("__", 1)[1].replace("[", "(").replace("]", ")") for f in pre.get_feature_names_out()]  # XGBoost forbids [ ]
    Zte = pd.DataFrame(pre.transform(Xte), columns=fn)
    ex = shap.TreeExplainer(clf); sv = ex(Zte)
    if sv.values.ndim == 3: sv = sv[:, :, 1]               # RF returns both classes
    shap.summary_plot(sv.values, Zte, show=False); plt.title(f"SHAP summary – {name}/{best}"); plt.tight_layout(); plt.savefig(out / "shap_summary.png", dpi=130); plt.close()
    s = pipe.predict_proba(Xte)[:, 1]; i_pos = int(np.argmax(s))
    shap.plots.waterfall(sv[i_pos], show=False); plt.title(f"SHAP waterfall – {ids[i_pos]}"); plt.tight_layout(); plt.savefig(out / "shap_waterfall_example.png", dpi=130); plt.close()
    pd.DataFrame(sv.values, columns=fn).assign(id=ids).to_csv(out / "shap_values_test.csv", index=False)
    # --- LIME (on transformed space, same model) ---
    Ztr = pre.transform(Xtr)
    lime_ex = LimeTabularExplainer(Ztr, feature_names=fn, class_names=["normal", "defect"], discretize_continuous=True, random_state=seed)
    lime_rows = []
    for j in range(len(Zte)) if name == "process" else np.argsort(-s)[:5]:
        e = lime_ex.explain_instance(Zte.values[j], clf.predict_proba, num_features=5)
        lime_rows.append({"id": ids[j], "lime": json.dumps(e.as_list())})
        if len(lime_rows) <= 3:
            e.as_pyplot_figure(); plt.title(f"LIME – {ids[j]}"); plt.tight_layout(); plt.savefig(out / f"lime_{ids[j]}.png", dpi=120); plt.close()
    pd.DataFrame(lime_rows).to_csv(out / "lime_explanations.csv", index=False)
    # --- per-row prediction table (used by consistency engine) ---
    top = [json.dumps(sorted(zip(fn, np.round(r.astype(float), 4).tolist()), key=lambda t: -abs(t[1]))[:3]) for r in sv.values]
    pd.DataFrame({"id": ids, "y_true": yte, "proc_prob": s, "proc_pred": (s >= 0.5).astype(int), "shap_top3": top,
                  "shap_sum_pos": sv.values.clip(min=0).sum(1)}).to_csv(out / "test_predictions.csv", index=False)
    (out / "metrics.json").write_text(json.dumps(res, indent=2, default=float))
    try:
        import os; os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")  # local file store; no server needed
        import mlflow
        mlflow.set_tracking_uri(f"file://{ROOT/'mlruns'}"); mlflow.set_experiment("explaininspect_tabular")
        with mlflow.start_run(run_name=f"{name}_{best}"):
            mlflow.log_params({"dataset": name, "best_model": best, "seed": seed})
            mlflow.log_metrics({k: v for k, v in res["models"][best].items() if k != "confusion_matrix"})
            mlflow.log_artifacts(str(out))
    except Exception as e:
        print("MLflow skipped:", e)
    print(json.dumps({k: res[k] for k in ("dataset", "best_model")} | {m: {k: round(v, 3) for k, v in d.items() if k != "confusion_matrix"} | {"cm": d["confusion_matrix"]} for m, d in res["models"].items()}, indent=1))
    print(pim.head(6).to_string(index=False))

if __name__ == "__main__":
    cfg = load_config(); set_seed(cfg["seed"])
    for ds in (sys.argv[1:] or ["ai4i", "process"]):
        run(ds, cfg)
