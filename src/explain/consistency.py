"""Stage 7a – Explanation Consistency Engine (rule-based, transparent).

Compares, per TEST image, the IMAGE explanation with the PROCESS explanation.
Only information available at inference time is used (no ground truth):

IMAGE verdict
  DEFECT   : cls_prob >= img_defect_prob AND YOLO found >=1 region AND
             Grad-CAM energy inside the (dilated) YOLO mask >= cam_on_segment_min
             -> the classifier, the segmenter and the heat-map point to the same place
  NORMAL   : cls_prob <= img_normal_prob AND YOLO found no region
  UNSURE   : anything else (models disagree, mid probability, or CAM not on segment)
PROCESS verdict
  DEFECT   : proc_prob >= proc_defect_prob AND the largest |SHAP| feature pushes towards defect
             AND LIME's top feature also pushes towards defect
  NORMAL   : proc_prob <= proc_normal_prob
  UNSURE   : otherwise
OUTCOME
  AGREEMENT    : both decisive and equal
  CONFLICT     : both decisive and opposite
  INCONCLUSIVE : at least one UNSURE
Explanation Consistency (%) = AGREEMENT / (AGREEMENT + CONFLICT) * 100
Agreement is statistical co-occurrence between two models; with SIMULATED
process logs it can never demonstrate physical causation.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config

R = ROOT / "results"

def cam_on_yolo(iid):
    cp, mp = R / "gradcam" / "cams_png" / f"{iid}.png", R / "yolo" / "pred_masks" / f"{iid}.png"  # CAM stored as 8-bit PNG
    if not cp.exists() or not mp.exists(): return np.nan
    cam = cv2.imread(str(cp), 0).astype(np.float32) / 255; m = cv2.imread(str(mp), 0) > 127
    if not m.any(): return 0.0
    m = cv2.dilate(m.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    return float((cam * m).sum() / (cam.sum() + 1e-8))

def build(cfg):
    c = cfg["consistency"]
    y = pd.read_csv(R / "yolo" / "yolo_test_predictions.csv")
    g = pd.read_csv(R / "gradcam" / "gradcam_test.csv")
    p = pd.read_csv(R / "tabular" / "process" / "test_predictions.csv").rename(columns={"id": "image_id"})
    l = pd.read_csv(R / "tabular" / "process" / "lime_explanations.csv").rename(columns={"id": "image_id"})
    logs = pd.read_csv(ROOT / cfg["outputs"]["process_logs_csv"])[["image_id", "category", "sim_signature_family"]]
    df = y.merge(g, on="image_id", suffixes=("", "_g")).merge(p, on="image_id").merge(l, on="image_id", how="left").merge(logs, on="image_id")
    df["cam_on_yolo"] = [cam_on_yolo(i) for i in df.image_id]
    def img_v(r):
        if r.cls_prob >= c["img_defect_prob"] and r.n_instances > 0 and r.cam_on_yolo >= c["cam_on_segment_min"]: return "DEFECT"
        if r.cls_prob <= c["img_normal_prob"] and r.n_instances == 0: return "NORMAL"
        return "UNSURE"
    def proc_v(r):
        top = json.loads(r.shap_top3)[0][1] if isinstance(r.shap_top3, str) else 0
        lime = json.loads(r.lime)[0][1] if isinstance(r.lime, str) else 0
        if r.proc_prob >= c["proc_defect_prob"] and top > 0 and lime > 0: return "DEFECT"
        if r.proc_prob <= c["proc_normal_prob"]: return "NORMAL"
        return "UNSURE"
    df["image_verdict"] = df.apply(img_v, axis=1); df["process_verdict"] = df.apply(proc_v, axis=1)
    df["consistency"] = np.where((df.image_verdict == "UNSURE") | (df.process_verdict == "UNSURE"), "INCONCLUSIVE",
                                 np.where(df.image_verdict == df.process_verdict, "AGREEMENT", "CONFLICT"))
    def why(r):
        if r.image_verdict == "UNSURE":
            if r.n_instances > 0 and r.cls_prob >= c["img_defect_prob"] and r.cam_on_yolo < c["cam_on_segment_min"]: ir = "Grad-CAM not on YOLO region"
            elif (r.n_instances > 0) != (r.cls_prob >= 0.5): ir = "classifier and YOLO disagree"
            else: ir = "classifier probability in uncertain band"
        else: ir = "image evidence decisive"
        pr = "process evidence decisive" if r.process_verdict != "UNSURE" else "process probability in uncertain band or SHAP/LIME disagree"
        return f"{ir}; {pr}"
    df["reason"] = df.apply(why, axis=1)
    return df

def main():
    cfg = load_config(); df = build(cfg); out = R / "consistency"; out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "consistency_test.csv", index=False)
    n = df.consistency.value_counts().to_dict(); a, k, i = n.get("AGREEMENT", 0), n.get("CONFLICT", 0), n.get("INCONCLUSIVE", 0); N = len(df)
    s = dict(n_test=N, agreement=a, conflict=k, inconclusive=i, comparable=a + k,
             explanation_consistency_pct=100 * a / (a + k) if a + k else None,
             agreement_pct=100 * a / N, conflict_pct=100 * k / N, inconclusive_pct=100 * i / N,
             by_category=pd.crosstab(df.category, df.consistency).to_dict(orient="index"),
             thresholds=cfg["consistency"],
             caveat="Process logs are SIMULATED; agreement shows two models co-vary, not physical causation.")
    (out / "consistency_metrics.json").write_text(json.dumps(s, indent=2, default=int)); print(json.dumps(s, indent=2, default=int))

if __name__ == "__main__":
    main()
