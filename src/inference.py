"""Live inference for a NEW uploaded image (used by the dashboard).

Loads the saved models once (no retraining):
  results/yolo/train/weights/best.pt      YOLOv8n-seg  -> defect masks + boxes
  results/gradcam/resnet18_best.pt        ResNet-18    -> P(defective) + Grad-CAM
Returns the same evidence fields the offline pipeline produces, so the
dashboard can show decision, location, confidence and attention for any image.
"""
from pathlib import Path
import cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
YOLO_W = ROOT / "results" / "yolo" / "train" / "weights" / "best.pt"
import os
CLS_V1, CLS_V2 = ROOT / "results" / "gradcam" / "resnet18_best.pt", ROOT / "results" / "classifier_v2" / "resnet18_v2.pt"
# v1 is the evaluated model. v2 (retrained with 920 extra good images) did NOT fix screws
# (see results/classifier_v2/metrics.json, docs/04 §9) and is only used if EI_CLASSIFIER=v2.
CLS_W = CLS_V2 if (os.environ.get("EI_CLASSIFIER") == "v2" and CLS_V2.exists()) else CLS_V1
CLS_SIZE = 224 if CLS_W == CLS_V2 else 320          # each version uses its own training resolution
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])
OOD_BANK = ROOT / "results" / "ood" / "feature_bank.npz"
OOD_W = ROOT / "results" / "ood" / "yolov8n-cls.pt"   # ImageNet-pretrained, NOT fine-tuned: generic "what object is this" features

def to_tensor(img640, size=320):
    """Exactly the classifier's training preprocessing (PIL bilinear resize + ImageNet norm)."""
    import torch
    from PIL import Image
    x = np.asarray(Image.fromarray(img640).resize((size, size), Image.BILINEAR), dtype=np.float32) / 255
    return torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]

def embed(oodm, img640):
    """L2-normalised generic ImageNet embedding (YOLOv8n-cls) of an RGB 640x640 image.
    The fine-tuned defect classifier's own features were tried first but collapse to
    'defect vs normal' and could not separate product types (AUROC 0.91, 35% detection)."""
    f = oodm.embed(img640[..., ::-1].copy(), imgsz=224, verbose=False)[0].cpu().numpy()
    return f / (np.linalg.norm(f) + 1e-8)

def ood_check(feat, bank):
    """Cosine distance to nearest training image; > threshold => product type not learned."""
    d = 1 - bank["feats"].astype(np.float32) @ feat; i = int(d.argmin())
    return float(d[i]), str(bank["cats"][i]), bool(d[i] > float(bank["threshold"]))

def load_models():
    """Raises a clear error if a dependency or weight file is missing."""
    import torch, torch.nn as nn
    from torchvision import models
    from ultralytics import YOLO
    for w in (YOLO_W, CLS_W):
        if not w.exists(): raise FileNotFoundError(f"missing model weights: {w.relative_to(ROOT)}")
    yolo = YOLO(str(YOLO_W))
    cls = models.resnet18(weights=None); cls.fc = nn.Linear(512, 2)
    cls.load_state_dict(torch.load(CLS_W, map_location="cpu", weights_only=True)); cls.eval()
    bank = dict(np.load(OOD_BANK)) if OOD_BANK.exists() and OOD_W.exists() else None
    if bank is not None: bank["model"] = YOLO(str(OOD_W))
    return yolo, cls, bank

def predict(rgb, yolo, cls, bank=None, conf=0.25, cls_size=CLS_SIZE):
    """rgb: HxWx3 uint8. Returns dict with decision + evidence (all at 640x640)."""
    import torch
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    if rgb is None or rgb.ndim != 3 or rgb.shape[2] != 3: raise ValueError("expected an RGB colour image")
    img = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA)
    # --- YOLO segmentation ---
    r = yolo.predict(img[..., ::-1], conf=conf, verbose=False, device="cpu")[0]   # YOLO expects BGR
    mask = np.zeros((640, 640), bool); boxes, confs = [], []
    if r.masks is not None:
        for m in r.masks.data.cpu().numpy(): mask |= cv2.resize(m, (640, 640), interpolation=cv2.INTER_NEAREST) > 0.5
        boxes = r.boxes.xyxy.cpu().numpy().round(1).tolist(); confs = r.boxes.conf.cpu().numpy().round(3).tolist()
    # --- classifier + Grad-CAM ---
    x = to_tensor(img, cls_size)
    with torch.no_grad(): p = float(torch.softmax(cls(x), 1)[0, 1])
    ood_dist, near_cat, is_ood = ood_check(embed(bank["model"], img), bank) if bank is not None else (float("nan"), "unknown", False)
    cam = GradCAM(model=cls, target_layers=[cls.layer4[-1]])(input_tensor=x, targets=[ClassifierOutputTarget(1)])[0]
    cam = cv2.resize(cam, (640, 640))
    heat = cv2.applyColorMap((cam * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1]
    cam_overlay = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
    dil = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    cam_on_yolo = float((cam * dil).sum() / (cam.sum() + 1e-8)) if mask.any() else 0.0
    ann = img.copy(); ann[mask] = (0.45 * ann[mask] + 0.55 * np.array([255, 40, 40])).astype(np.uint8)
    for b in boxes: cv2.rectangle(ann, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 220, 0), 2)
    return dict(image=img, annotated=ann, cam_overlay=cam_overlay, mask=mask, boxes=boxes, confs=confs,
                n_instances=len(confs), max_conf=max(confs) if confs else 0.0, cls_prob=p,
                defect_area_frac=float(mask.mean()), cam_on_yolo=cam_on_yolo,
                ood_distance=ood_dist, nearest_category=near_cat, out_of_scope=is_ood,
                ood_threshold=float(bank["threshold"]) if bank is not None else float("nan"),
                decision=decide(is_ood, len(confs), p))

def _where(box, size=640):
    """Plain-language position of a box on the 640x640 image, e.g. 'upper-left'."""
    cx, cy = (box[0] + box[2]) / 2 / size, (box[1] + box[3]) / 2 / size
    v = "upper" if cy < 1 / 3 else ("lower" if cy > 2 / 3 else "middle")
    h = "left" if cx < 1 / 3 else ("right" if cx > 2 / 3 else "centre")
    return "centre" if (v, h) == ("middle", "centre") else f"{v}-{h}"

def explain(o):
    """WHY (evidence behind the decision) and WHERE (each located defect) for the dashboard."""
    where = []
    for i, (b, c) in enumerate(zip(o["boxes"], o["confs"]), 1):
        area = 100 * (b[2] - b[0]) * (b[3] - b[1]) / 640 ** 2
        where.append(dict(region=i, position=_where(b), x1=int(b[0]), y1=int(b[1]), x2=int(b[2]), y2=int(b[3]),
                          size_pct_of_image=round(area, 2), yolo_confidence=round(c, 2)))
    why = []
    if o["out_of_scope"]:
        why.append(f"Product not recognised: similarity distance {o['ood_distance']:.3f} is above the in-scope limit {o['ood_threshold']:.3f} "
                   f"(closest trained product: {o['nearest_category']}).")
        return why, where
    why.append(f"Recognised as **{o['nearest_category']}** (distance {o['ood_distance']:.3f} ≤ {o['ood_threshold']:.3f}), so the specialist models apply.")
    if o["n_instances"]:
        best = max(where, key=lambda w: w["yolo_confidence"])
        why.append(f"YOLO outlined **{o['n_instances']} defect region(s)**; the strongest is in the **{best['position']}** "
                   f"(confidence {best['yolo_confidence']:.2f}, {best['size_pct_of_image']}% of the image).")
    else:
        why.append("YOLO found **no defect region** (no outline above confidence 0.25).")
    why.append(f"The classifier gives P(defective) = **{o['cls_prob']:.2f}** ({'above' if o['cls_prob'] >= 0.5 else 'below'} 0.5).")
    if o["n_instances"]:
        ok = o["cam_on_yolo"] >= 0.3
        why.append(f"Grad-CAM: **{100 * o['cam_on_yolo']:.0f}%** of the classifier's attention lies on the YOLO region – "
                   + ("both models point at the same place (consistent evidence)." if ok else "the classifier is looking elsewhere (background-bias risk)."))
    rule = {"DEFECTIVE": "Rule: a localised defect (YOLO region) ⇒ DEFECTIVE.",
            "NEEDS REVIEW": "Rule: classifier suspicious but nothing localised ⇒ NEEDS REVIEW (never auto-accepted).",
            "NORMAL": "Rule: no region and classifier below 0.5 ⇒ NORMAL."}[o["decision"]]
    why.append(rule)
    return why, where

def decide(out_of_scope, n_regions, cls_prob):
    """Live decision rule (validated on 200 unseen good parts + the 117-image test split):
    OUT OF SCOPE  product type not learned (OOD gate)
    DEFECTIVE     YOLO localises a defect (precision 1.00 on test; 3/200 unseen good parts)
    NEEDS REVIEW  classifier suspects a defect but nothing is localised – unlocalised, and the
                  classifier is validated as unreliable for screws (median P 0.88 on good screws)
    NORMAL        neither model finds evidence of a defect"""
    if out_of_scope: return "OUT OF SCOPE"
    if n_regions > 0: return "DEFECTIVE"
    if cls_prob >= 0.5: return "NEEDS REVIEW"
    return "NORMAL"
