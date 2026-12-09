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
CLS_W = ROOT / "results" / "gradcam" / "resnet18_best.pt"
MEAN, STD = np.array([0.485, 0.456, 0.406]), np.array([0.229, 0.224, 0.225])

def load_models():
    """Raises a clear error if a dependency or weight file is missing."""
    import torch, torch.nn as nn
    from torchvision import models
    from ultralytics import YOLO
    for w in (YOLO_W, CLS_W):
        if not w.exists(): raise FileNotFoundError(f"missing model weights: {w.relative_to(ROOT)}")
    yolo = YOLO(str(YOLO_W))
    cls = models.resnet18(weights=None); cls.fc = nn.Linear(512, 2)
    cls.load_state_dict(torch.load(CLS_W, map_location="cpu")); cls.eval()
    return yolo, cls

def predict(rgb, yolo, cls, conf=0.25, cls_size=320):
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
    x = cv2.resize(img, (cls_size, cls_size)).astype(np.float32) / 255
    x = torch.tensor(((x - MEAN) / STD).transpose(2, 0, 1), dtype=torch.float32)[None]
    with torch.no_grad(): p = float(torch.softmax(cls(x), 1)[0, 1])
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
                decision="DEFECTIVE" if (p >= 0.5 or confs) else "NORMAL")
