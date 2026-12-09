"""Out-of-scope (OOD) gate for live uploads + live-path validation.

Why: the models only learned 5 product types. Any other object is 'unusual'
to them and gets rejected as DEFECTIVE. The gate refuses to judge products
that are far from everything seen in training.

Bank      : generic ImageNet (YOLOv8n-cls) embeddings of all TRAIN images (+category).
Score     : cosine distance to nearest training image.
Threshold : val_percentile of VALIDATION-image scores (test never used to set it).
Evaluated : TEST (in-scope) vs 10 unseen MVTec categories (out-of-scope) -> AUROC,
            detection rate; plus user example images in data/ood_examples/.
Live check: unused MVTec train/good images of the 5 categories run through the
            full live path -> false-rejection rate on genuinely good products.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config
from src.inference import load_models, embed, predict, ood_check, OOD_W
from sklearn.metrics import roc_auc_score

def read640(p):
    img = cv2.imread(str(p), cv2.IMREAD_COLOR); return cv2.cvtColor(cv2.resize(img, (640, 640), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)

def main(stage):
    cfg = load_config(); oc = cfg["ood"]; out = ROOT / "results" / "ood"; out.mkdir(parents=True, exist_ok=True)
    yolo, cls, _ = load_models(); split = pd.read_csv(ROOT / cfg["outputs"]["split_csv"])
    from ultralytics import YOLO
    oodm = YOLO(str(OOD_W)); feat = lambda rgb: embed(oodm, rgb)
    yimg = lambda r: ROOT / "data/processed/yolo/images" / r.split / f"{r.image_id}.png"
    if stage == "bank":
        tr, va = split[split.split == "train"], split[split.split == "val"]
        F = np.stack([feat(cv2.cvtColor(cv2.imread(str(yimg(r))), cv2.COLOR_BGR2RGB)) for r in tr.itertuples()])
        bank = {"feats": F.astype(np.float16), "cats": tr.category.values.astype(str), "threshold": np.float32(1.0)}
        dv = np.array([ood_check(feat(cv2.cvtColor(cv2.imread(str(yimg(r))), cv2.COLOR_BGR2RGB)), bank)[0] for r in va.itertuples()])
        bank["threshold"] = np.float32(np.percentile(dv, oc["val_percentile"]))
        np.savez_compressed(out / "feature_bank.npz", **bank)
        print(f"bank {F.shape}, threshold (val p{oc['val_percentile']}) = {bank['threshold']:.4f}, val max {dv.max():.4f}")
    elif stage == "ood":
        bank = dict(np.load(out / "feature_bank.npz")); rows = []
        for r in split[split.split == "test"].itertuples():
            d, c, o = ood_check(feat(cv2.cvtColor(cv2.imread(str(yimg(r))), cv2.COLOR_BGR2RGB)), bank)
            rows.append(dict(source="test_in_scope", category=r.category, file=r.image_id, dist=d, nearest=c, flagged=o))
        unseen = sorted({p.name for p in (ROOT / "dataset").iterdir() if p.is_dir()} - set(cfg["categories"]))
        rng = np.random.default_rng(cfg["seed"])
        for c in unseen:
            fs = sorted((ROOT / "dataset" / c / "test").glob("*/*.png")); fs = [fs[i] for i in rng.choice(len(fs), min(oc["n_ood_per_category"], len(fs)), replace=False)]
            for f in fs:
                d, n, o = ood_check(feat(read640(f)), bank); rows.append(dict(source="unseen_category", category=c, file=str(f.relative_to(ROOT)), dist=d, nearest=n, flagged=o))
        for f in sorted((ROOT / "data" / "ood_examples").glob("*")):
            d, n, o = ood_check(feat(read640(f)), bank); rows.append(dict(source="user_example", category="other", file=f.name, dist=d, nearest=n, flagged=o))
        df = pd.DataFrame(rows); df.to_csv(out / "ood_eval.csv", index=False)
        ins, oos = df[df.source == "test_in_scope"], df[df.source == "unseen_category"]
        m = dict(threshold=float(bank["threshold"]), n_test_in_scope=len(ins), in_scope_wrongly_flagged=int(ins.flagged.sum()),
                 n_unseen=len(oos), unseen_detected=int(oos.flagged.sum()), unseen_detection_rate=float(oos.flagged.mean()),
                 auroc=float(roc_auc_score(np.r_[np.zeros(len(ins)), np.ones(len(oos))], np.r_[ins.dist, oos.dist])),
                 per_unseen_category=oos.groupby("category").flagged.mean().round(2).to_dict(),
                 user_examples=df[df.source == "user_example"][["file", "dist", "flagged"]].to_dict(orient="records"))
        (out / "ood_metrics.json").write_text(json.dumps(m, indent=2)); print(json.dumps(m, indent=2))
    elif stage == "live_test":
        # the live decision rule applied to the stored TEST outputs (no retraining, same models)
        from src.inference import decide
        g = pd.read_csv(ROOT / "results/gradcam/gradcam_test.csv").merge(pd.read_csv(ROOT / "results/yolo/yolo_test_predictions.csv")[["image_id", "n_instances"]], on="image_id")
        oe = pd.read_csv(out / "ood_eval.csv"); oe = oe[oe.source == "test_in_scope"].rename(columns={"file": "image_id"})[["image_id", "flagged"]]
        g = g.merge(oe, on="image_id"); g["decision"] = [decide(o, n, p) for o, n, p in zip(g.flagged, g.n_instances, g.cls_prob)]
        t = pd.crosstab(g.gt_label.map({0: "good", 1: "defective"}), g.decision); t.to_csv(out / "live_rule_on_test.csv"); print(t)
        (out / "live_rule_on_test.json").write_text(json.dumps(t.to_dict(orient="index"), indent=2, default=int))
    elif stage == "live_good":
        bank = dict(np.load(out / "feature_bank.npz")); bank["model"] = oodm; used = set(split.img_path); rows = []
        for c in cfg["categories"]:
            fs = [f for f in sorted((ROOT / "dataset" / c / "train" / "good").glob("*.png")) if str(f.relative_to(ROOT)) not in used][: oc["n_heldout_good"]]
            for f in fs:
                o = predict(read640(f), yolo, cls, bank)
                rows.append(dict(category=c, file=f.name, decision=o["decision"], cls_prob=o["cls_prob"], yolo_regions=o["n_instances"], ood_dist=o["ood_distance"]))
        df = pd.DataFrame(rows); df.to_csv(out / "live_heldout_good.csv", index=False)
        from src.inference import CLS_W
        m = dict(classifier=CLS_W.name, n=len(df), decisions=df.decision.value_counts().to_dict(),
                 false_rejection_rate=float((df.decision == "DEFECTIVE").mean()),
                 auto_accept_rate=float((df.decision == "NORMAL").mean()),
                 per_category=df.groupby("category").decision.value_counts().unstack(fill_value=0).to_dict(orient="index"),
                 rejected_by=dict(classifier=int((df.cls_prob >= .5).sum()), yolo=int((df.yolo_regions > 0).sum())))
        (out / "live_heldout_good_metrics.json").write_text(json.dumps(m, indent=2, default=int)); print(json.dumps(m, indent=2, default=int))

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "bank")
