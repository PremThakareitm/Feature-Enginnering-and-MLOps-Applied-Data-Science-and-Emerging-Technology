"""Fine-tune YOLOv8-seg on MVTec defects and evaluate on the held-out TEST split.

Usage: python src/vision/yolo_train_eval.py --data <yolo_dir> --masks <gt_mask_dir> --out results/yolo
Metrics (test split only, never seen in training):
  - Ultralytics box/mask mAP50, mAP50-95
  - image-level precision / recall / F1 (defective = >=1 instance with conf >= conf)
  - pixel IoU and Dice of predicted union mask vs ground truth (defective images)
  - inference time per image (ms)
"""
import argparse, json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_config, set_seed

def iou_dice(pred, gt):
    inter = np.logical_and(pred, gt).sum(); union = np.logical_or(pred, gt).sum(); s = pred.sum() + gt.sum()
    return (inter / union if union else 1.0), (2 * inter / s if s else 1.0)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default="results/yolo"); ap.add_argument("--skip_train", action="store_true")
    a = ap.parse_args()
    cfg = load_config(); tc = cfg["yolo_train"]; set_seed(cfg["seed"])
    from ultralytics import YOLO
    out = Path(a.out).resolve(); out.mkdir(parents=True, exist_ok=True)
    data_yaml = Path(a.data) / "data.yaml"
    data_yaml.write_text(f"path: {Path(a.data).resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: defect\n")
    weights = out / "train" / "weights" / "best.pt"
    if not a.skip_train:
        YOLO(tc["model"]).train(data=str(data_yaml), epochs=tc["epochs"], imgsz=cfg["yolo"]["imgsz"], batch=tc["batch"],
                                patience=tc["patience"], seed=cfg["seed"], deterministic=True,
                                project=str(out), name="train", exist_ok=True, plots=True)
    model = YOLO(str(weights))
    v = model.val(data=str(data_yaml), split="test", imgsz=cfg["yolo"]["imgsz"], project=str(out), name="val_test", exist_ok=True)
    summary = {"box_mAP50": float(v.box.map50), "box_mAP50_95": float(v.box.map),
               "mask_mAP50": float(v.seg.map50), "mask_mAP50_95": float(v.seg.map)}
    rows, mdir = [], out / "pred_masks"; mdir.mkdir(exist_ok=True)
    for img in sorted((Path(a.data) / "images" / "test").glob("*.jpg")):
        iid = img.stem; gt_label = int((Path(a.data) / "labels" / "test" / f"{iid}.txt").read_text().strip() != "")
        t0 = time.perf_counter(); r = model.predict(str(img), conf=tc["conf"], verbose=False)[0]; ms = (time.perf_counter() - t0) * 1000
        h, w = r.orig_shape; pred = np.zeros((h, w), bool); boxes, confs = [], []
        if r.masks is not None:
            for m in r.masks.data.cpu().numpy():
                pred |= cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
            boxes = r.boxes.xyxy.cpu().numpy().round(1).tolist(); confs = r.boxes.conf.cpu().numpy().round(4).tolist()
        cv2.imwrite(str(mdir / f"{iid}.png"), pred.astype(np.uint8) * 255)
        row = dict(image_id=iid, gt_label=gt_label, pred_label=int(len(confs) > 0), n_instances=len(confs),
                   max_conf=max(confs) if confs else 0.0, boxes=json.dumps(boxes), confs=json.dumps(confs),
                   defect_area_frac=float(pred.mean()), infer_ms=ms, iou=np.nan, dice=np.nan)
        gtp = Path(a.masks) / f"{iid}.png"
        if gt_label and gtp.exists():
            row["iou"], row["dice"] = iou_dice(pred, cv2.imread(str(gtp), 0) > 127)
        rows.append(row)
    df = pd.DataFrame(rows); df.to_csv(out / "yolo_test_predictions.csv", index=False)
    tp = ((df.pred_label == 1) & (df.gt_label == 1)).sum(); fp = ((df.pred_label == 1) & (df.gt_label == 0)).sum()
    fn = ((df.pred_label == 0) & (df.gt_label == 1)).sum(); tn = ((df.pred_label == 0) & (df.gt_label == 0)).sum()
    p = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
    summary.update(dict(n_test=len(df), tp=int(tp), fp=int(fp), fn=int(fn), tn=int(tn), image_precision=p, image_recall=rc,
                        image_f1=2 * p * rc / (p + rc) if p + rc else 0.0, image_accuracy=(tp + tn) / len(df),
                        mean_mask_iou_defective=float(df.iou.mean()), mean_mask_dice_defective=float(df.dice.mean()),
                        mean_infer_ms=float(df.infer_ms.iloc[1:].mean()), conf_threshold=tc["conf"]))
    (out / "yolo_metrics.json").write_text(json.dumps(summary, indent=2)); print(json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()
