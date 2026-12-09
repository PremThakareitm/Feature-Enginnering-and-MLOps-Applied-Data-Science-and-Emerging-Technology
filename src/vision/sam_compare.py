"""Stage 4 – SAM vs YOLO on the same TEST images.

SAM is a promptable segmenter, NOT a defect classifier: it only refines a
region it is pointed at. Two prompt sources are compared:
  sam_yolo : SAM prompted with YOLO's predicted boxes (deployable pipeline)
  sam_gt   : SAM prompted with ground-truth boxes (oracle upper bound)
Both, plus YOLO's own masks, are scored with IoU and Dice against GT masks
on defective test images. Per-image inference time is recorded.
Usage: python src/vision/sam_compare.py --data yolo --masks masks --yolo results/yolo --out results/sam
"""
import argparse, json, sys, time, urllib.request
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_config, set_seed

def iou_dice(p, g):
    i = (p & g).sum(); u = (p | g).sum(); s = p.sum() + g.sum()
    return (i / u if u else 1.0), (2 * i / s if s else 1.0)

def main():
    ap = argparse.ArgumentParser()
    for k in ("data", "masks", "yolo"): ap.add_argument(f"--{k}", required=True)
    ap.add_argument("--out", default="results/sam"); a = ap.parse_args()
    cfg = load_config(); sc = cfg["sam"]; set_seed(cfg["seed"]); dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); (out / "masks_sam_yolo").mkdir(parents=True, exist_ok=True); (out / "masks_sam_gt").mkdir(exist_ok=True); (out / "panels").mkdir(exist_ok=True)
    ck = out / Path(sc["checkpoint_url"]).name
    if not ck.exists(): urllib.request.urlretrieve(sc["checkpoint_url"], ck)
    from segment_anything import SamPredictor, sam_model_registry
    pred = SamPredictor(sam_model_registry[sc["model_type"]](checkpoint=str(ck)).to(dev))
    yp = pd.read_csv(Path(a.yolo) / "yolo_test_predictions.csv").set_index("image_id")
    rows = []
    for mp in sorted(Path(a.masks).glob("*.png")):
        iid = mp.stem; img_p = Path(a.data) / "images" / "test" / f"{iid}.jpg"
        if not img_p.exists() or iid not in yp.index: continue          # only TEST images
        img = cv2.cvtColor(cv2.imread(str(img_p)), cv2.COLOR_BGR2RGB); gt = cv2.imread(str(mp), 0) > 127
        t0 = time.perf_counter(); pred.set_image(img); t_embed = (time.perf_counter() - t0) * 1000
        def run(boxes):
            m = np.zeros(gt.shape, bool); t = time.perf_counter()
            for b in boxes:
                mk, sc_, _ = pred.predict(box=np.array(b), multimask_output=False); m |= mk[0]
            return m, (time.perf_counter() - t) * 1000
        yb = json.loads(yp.loc[iid, "boxes"])
        n, lab, st, _ = cv2.connectedComponentsWithStats(gt.astype(np.uint8))
        gb = [[st[k, 0], st[k, 1], st[k, 0] + st[k, 2], st[k, 1] + st[k, 3]] for k in range(1, n) if st[k, 4] >= 5]
        m_sy, t_sy = run(yb); m_sg, t_sg = run(gb)
        m_y = cv2.imread(str(Path(a.yolo) / "pred_masks" / f"{iid}.png"), 0) > 127
        cv2.imwrite(str(out / "masks_sam_yolo" / f"{iid}.png"), m_sy.astype(np.uint8) * 255)
        cv2.imwrite(str(out / "masks_sam_gt" / f"{iid}.png"), m_sg.astype(np.uint8) * 255)
        r = dict(image_id=iid, n_yolo_boxes=len(yb), n_gt_boxes=len(gb), sam_embed_ms=t_embed,
                 sam_yolo_ms=t_embed + t_sy, sam_gt_ms=t_embed + t_sg, yolo_ms=float(yp.loc[iid, "infer_ms"]))
        for k, m in (("yolo", m_y), ("sam_yolo", m_sy), ("sam_gt", m_sg)):
            r[f"{k}_iou"], r[f"{k}_dice"] = iou_dice(m, gt)
        rows.append(r)
        def tint(m, col):
            o = img.copy(); o[m] = (0.5 * o[m] + 0.5 * np.array(col)).astype(np.uint8); return o
        panel = np.hstack([img, tint(gt, (0, 255, 0)), tint(m_y, (255, 0, 0)), tint(m_sy, (0, 0, 255)), tint(m_sg, (255, 0, 255))])
        cv2.imwrite(str(out / "panels" / f"{iid}.jpg"), cv2.cvtColor(cv2.resize(panel, (5 * 320, 320)), cv2.COLOR_RGB2BGR))
    df = pd.DataFrame(rows); df.to_csv(out / "sam_vs_yolo_test.csv", index=False)
    summ = {"n_defective_test_images": len(df), "panel_columns": "original | GT | YOLO | SAM(YOLO box) | SAM(GT box)"}
    for k in ("yolo", "sam_yolo", "sam_gt"):
        summ[f"{k}_mean_iou"] = float(df[f"{k}_iou"].mean()); summ[f"{k}_mean_dice"] = float(df[f"{k}_dice"].mean())
    summ.update(yolo_mean_ms=float(df.yolo_ms.mean()), sam_yolo_mean_ms=float(df.sam_yolo_ms.mean()), sam_gt_mean_ms=float(df.sam_gt_ms.mean()),
                note="sam_yolo on images where YOLO found no box yields an empty mask (IoU 0): SAM cannot detect on its own.")
    (out / "sam_metrics.json").write_text(json.dumps(summ, indent=2)); print(json.dumps(summ, indent=2))

if __name__ == "__main__":
    main()
