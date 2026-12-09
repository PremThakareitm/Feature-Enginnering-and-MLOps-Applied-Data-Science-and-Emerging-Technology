"""Calibrate + evaluate the zero-shot general screener (src/general_screen.py).

calib : MVTec categories NOT used by the trained models (cable, capsule, grid, leather, pill,
        tile, toothbrush, transistor, wood, zipper) – n_per normal + n_per defective each.
        Threshold = maximiser of balanced accuracy; uncertain band = +-0.05 around it.
web   : real web photos (Openverse/Wikimedia, CC licences) in data/web_test/ with labels
        in labels.csv (query label, then visually verified; ambiguous images excluded).
Usage: python src/eval/eval_general_screen.py calib | web
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config
from src.general_screen import GeneralScreener, CALIB
OUT = ROOT / "results" / "general"

def rgb(p): return cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)

def calib(n_per=12):
    cfg = load_config(); rng = np.random.default_rng(cfg["seed"]); g = GeneralScreener(); rows = []
    for c in sorted({p.name for p in (ROOT / "dataset").iterdir() if p.is_dir()} - set(cfg["categories"])):
        good = sorted((ROOT / "dataset" / c / "test" / "good").glob("*.png"))
        bad = sorted(f for f in (ROOT / "dataset" / c / "test").glob("*/*.png") if f.parent.name != "good")
        for lab, fs in ((0, good), (1, bad)):
            for f in [fs[i] for i in rng.choice(len(fs), min(n_per, len(fs)), replace=False)]:
                r = g.screen(rgb(f), heatmap=False); rows.append(dict(category=c, file=str(f.relative_to(ROOT)), label=lab, **r))
    df = pd.DataFrame(rows); OUT.mkdir(parents=True, exist_ok=True); df.to_csv(OUT / "calib_mvtec_unseen.csv", index=False)
    ts = np.linspace(0.05, 0.95, 181); ba = [balanced_accuracy_score(df.label, df.score >= t) for t in ts]; t = float(ts[int(np.argmax(ba))])
    cal = dict(threshold=t, uncertain_band=0.05, calib_n=len(df), calib_auroc=float(roc_auc_score(df.label, df.score)),
               calib_balanced_acc=float(max(ba)), per_category_auroc={c: float(roc_auc_score(d.label, d.score)) for c, d in df.groupby("category")},
               auto_named_as=df.groupby("category").object.agg(lambda s: s.value_counts().index[0]).to_dict())
    CALIB.write_text(json.dumps(cal, indent=2)); print(json.dumps(cal, indent=2))

def web():
    g = GeneralScreener(); lab = pd.read_csv(ROOT / "data/web_test/labels.csv"); rows = []
    for r in lab.itertuples():
        o = g.screen(rgb(ROOT / "data/web_test" / r.file)); rows.append(dict(file=r.file, label=r.label, object=o["object"], score=o["score"], decision=o["decision"]))
    df = pd.DataFrame(rows); df.to_csv(OUT / "web_eval.csv", index=False); dec = df[df.decision != "UNCERTAIN"]
    m = dict(n=len(df), auroc=float(roc_auc_score(df.label, df.score)), n_uncertain=int((df.decision == "UNCERTAIN").sum()),
             accuracy_on_decided=float(((dec.decision == "DEFECTIVE") == (dec.label == 1)).mean()),
             confusion=pd.crosstab(df.label.map({0: "normal", 1: "defective"}), df.decision).to_dict(orient="index"))
    (OUT / "web_metrics.json").write_text(json.dumps(m, indent=2, default=int)); print(json.dumps(m, indent=2, default=int))

if __name__ == "__main__":
    {"calib": calib, "web": web}[sys.argv[1]]()
