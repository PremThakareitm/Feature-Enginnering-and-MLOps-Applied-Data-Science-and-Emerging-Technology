"""Stage 7b – Failure-case taxonomy built only from real model outputs on TEST.

Final image decision = defective if classifier prob >= 0.5 OR YOLO found a region
(conservative audit rule: either detector can reject).
Categories (one image can have several; 'primary' = first in this priority):
  False Acceptance     gt defective, final decision normal (defective product shipped)
  Missed Defect        gt defective, YOLO found no region (localisation miss, even if classifier rejected)
  False Rejection      gt normal, final decision defective (good product scrapped)
  Background Bias      gt defective, rejected, but Grad-CAM inside-mask share < inside_share_bias
  Poor Segmentation    gt defective, YOLO found region but IoU < poor_seg_iou
  Explanation Conflict consistency outcome CONFLICT
  Uncertain Explanation consistency outcome INCONCLUSIVE (and not already a hard error)
"""
import json, sys
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config

PRIORITY = ["False Acceptance", "Missed Defect", "False Rejection", "Background Bias", "Poor Segmentation", "Explanation Conflict", "Uncertain Explanation"]
GUIDE = {
    "False Acceptance": ("Subtle/small or logical defect below detector sensitivity", "Lower reject threshold for this category; add hard examples; human re-inspection of low-margin passes"),
    "Missed Defect": ("YOLO did not localise the defect (small area, low contrast, few training instances)", "Add more annotated instances; higher input resolution or tiling; tune YOLO confidence"),
    "False Rejection": ("Normal texture/lighting variation resembles a defect", "Add more defect-free images of this category; calibrate threshold on validation set"),
    "Background Bias": ("Classifier decision driven by context outside the defect (possible shortcut)", "Mask/crop augmentation, background randomisation, retrain and re-audit Grad-CAM"),
    "Poor Segmentation": ("Boundary of defect poorly delineated (thin/irregular shape)", "Refine with SAM using YOLO box; more epochs or larger seg model"),
    "Explanation Conflict": ("Image and process models disagree (process-silent defect or spurious process excursion)", "Route to human auditor; check machine logs for the batch; do not auto-decide"),
    "Uncertain Explanation": ("At least one explanation not decisive", "Request second image / re-measurement; human review"),
}

def main():
    cfg = load_config(); R = ROOT / "results"; c = cfg["consistency"]; gc = cfg["gradcam"]
    df = pd.read_csv(R / "consistency" / "consistency_test.csv")
    sam = pd.read_csv(R / "sam" / "sam_vs_yolo_test.csv")[["image_id", "sam_yolo_iou", "sam_gt_iou"]] if (R / "sam" / "sam_vs_yolo_test.csv").exists() else pd.DataFrame(columns=["image_id"])
    df = df.merge(sam, on="image_id", how="left")
    df["final_pred"] = ((df.cls_prob >= 0.5) | (df.n_instances > 0)).astype(int)
    rows = []
    for r in df.itertuples():
        cats = []
        if r.gt_label == 1 and r.final_pred == 0: cats.append("False Acceptance")
        if r.gt_label == 1 and r.n_instances == 0: cats.append("Missed Defect")
        if r.gt_label == 0 and r.final_pred == 1: cats.append("False Rejection")
        if r.gt_label == 1 and r.final_pred == 1 and pd.notna(r.inside_share) and r.inside_share < gc["inside_share_bias"]: cats.append("Background Bias")
        if r.gt_label == 1 and r.n_instances > 0 and pd.notna(r.iou) and r.iou < c["poor_seg_iou"]: cats.append("Poor Segmentation")
        if r.consistency == "CONFLICT": cats.append("Explanation Conflict")
        if r.consistency == "INCONCLUSIVE" and not cats: cats.append("Uncertain Explanation")
        if not cats: continue
        prim = min(cats, key=PRIORITY.index)
        rows.append(dict(image_id=r.image_id, category=r.category, gt_label=r.gt_label, predicted_label=r.final_pred,
                         yolo_output=f"{r.n_instances} region(s), max conf {r.max_conf:.2f}, IoU {r.iou:.2f}" if pd.notna(r.iou) else f"{r.n_instances} region(s), max conf {r.max_conf:.2f}",
                         sam_output=f"SAM(YOLO box) IoU {r.sam_yolo_iou:.2f}; SAM(GT box) IoU {r.sam_gt_iou:.2f}" if pd.notna(getattr(r, "sam_yolo_iou", float("nan"))) else "n/a (normal image)",
                         gradcam_output=f"cls prob {r.cls_prob:.2f}; CAM on YOLO {r.cam_on_yolo:.2f}" + (f"; inside GT {r.inside_share:.2f}" if pd.notna(r.inside_share) else ""),
                         shap_explanation=r.shap_top3, lime_explanation=r.lime, process_prob=round(r.proc_prob, 3),
                         consistency=r.consistency, failure_categories="; ".join(cats), primary_category=prim,
                         probable_reason=GUIDE[prim][0], corrective_action=GUIDE[prim][1]))
    f = pd.DataFrame(rows); out = R / "failures"; out.mkdir(parents=True, exist_ok=True)
    f.to_csv(out / "failure_cases.csv", index=False)
    counts = {k: int(f.failure_categories.str.contains(k).sum()) for k in PRIORITY}
    prim = f.primary_category.value_counts().reindex(PRIORITY, fill_value=0)
    pd.crosstab(f.category, f.primary_category).to_csv(out / "failures_by_product.csv")
    fig, ax = plt.subplots(figsize=(8, 4)); prim.plot.barh(ax=ax, color="#c0504d"); ax.invert_yaxis()
    ax.set_title(f"Primary failure category – {len(f)} of {len(df)} test images"); ax.set_xlabel("images"); plt.tight_layout(); plt.savefig(out / "failure_categories.png", dpi=130)
    s = dict(n_test=len(df), n_with_any_failure=len(f), any_category_counts=counts, primary_counts=prim.to_dict())
    (out / "failure_summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=2))

if __name__ == "__main__":
    main()
