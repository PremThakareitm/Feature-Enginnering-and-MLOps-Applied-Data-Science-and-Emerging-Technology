"""Stage 5 – ResNet-18 normal/defective classifier + Grad-CAM attention audit.

Train on TRAIN, select epoch by VAL F1, report on TEST only.
For every test image a Grad-CAM map for class 'defective' is saved. For
defective test images we measure, against the GROUND-TRUTH mask:
  inside_share  = sum(CAM * mask) / sum(CAM)   (share of attention on the defect)
  area_frac     = mask area / image area       (what uniform attention would give)
  lift          = inside_share / area_frac     (>1 means focus beyond chance)
  pointing_hit  = CAM argmax falls inside the (5px-dilated) defect mask
Grad-CAM is a coarse (10x10 at 320px), post-hoc heuristic: high overlap is
evidence of focus, not proof of correct reasoning.
Usage: python src/vision/gradcam_classifier.py --data yolo --masks masks --out results/gradcam
"""
import argparse, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import load_config, set_seed

MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

class DS(Dataset):
    def __init__(self, root, split, size, train):
        self.files = sorted((Path(root) / "images" / split).glob("*.jpg"))
        self.y = [int((Path(root) / "labels" / split / f"{f.stem}.txt").read_text().strip() != "") for f in self.files]
        aug = [transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.ColorJitter(0.1, 0.1)] if train else []
        self.tf = transforms.Compose([transforms.ToPILImage(), transforms.Resize((size, size)), *aug, transforms.ToTensor(), transforms.Normalize(MEAN, STD)])
    def __len__(self): return len(self.files)
    def __getitem__(self, i):
        img = cv2.cvtColor(cv2.imread(str(self.files[i])), cv2.COLOR_BGR2RGB)
        return self.tf(img), self.y[i], self.files[i].stem

def evaluate(model, dl, dev):
    model.eval(); P, Y, I = [], [], []
    with torch.no_grad():
        for x, y, ids in dl:
            P += torch.softmax(model(x.to(dev)), 1)[:, 1].cpu().tolist(); Y += y.tolist(); I += list(ids)
    return np.array(P), np.array(Y), I

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--masks", required=True)
    ap.add_argument("--out", default="results/gradcam"); a = ap.parse_args()
    cfg = load_config(); gc = cfg["gradcam"]; set_seed(cfg["seed"]); dev = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out); (out / "overlays").mkdir(parents=True, exist_ok=True); (out / "cams").mkdir(exist_ok=True)
    tr, va, te = (DS(a.data, s, gc["img_size"], s == "train") for s in ("train", "val", "test"))
    g = torch.Generator().manual_seed(cfg["seed"])
    dl = lambda d, sh: DataLoader(d, batch_size=gc["batch"], shuffle=sh, num_workers=2, generator=g)
    model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1); model.fc = nn.Linear(512, 2); model.to(dev)
    w = torch.tensor([1.0, (np.array(tr.y) == 0).sum() / max(sum(tr.y), 1)], dtype=torch.float, device=dev)
    opt = torch.optim.AdamW(model.parameters(), lr=gc["lr"], weight_decay=1e-4); lossf = nn.CrossEntropyLoss(weight=w)
    best, log = -1, []
    for ep in range(gc["epochs"]):
        model.train(); tot = 0
        for x, y, _ in dl(tr, True):
            opt.zero_grad(); l = lossf(model(x.to(dev)), y.to(dev)); l.backward(); opt.step(); tot += l.item() * len(y)
        p, y, _ = evaluate(model, dl(va, False), dev); f1 = f1_score(y, p >= 0.5)
        log.append({"epoch": ep + 1, "train_loss": tot / len(tr), "val_f1": f1}); print(log[-1], flush=True)
        if f1 > best: best = f1; torch.save(model.state_dict(), out / "resnet18_best.pt")
    pd.DataFrame(log).to_csv(out / "train_log.csv", index=False)
    model.load_state_dict(torch.load(out / "resnet18_best.pt", map_location=dev))
    p, y, ids = evaluate(model, dl(te, False), dev); pr = (p >= 0.5).astype(int)
    m = dict(accuracy=accuracy_score(y, pr), precision=precision_score(y, pr), recall=recall_score(y, pr), f1=f1_score(y, pr),
             roc_auc=roc_auc_score(y, p), confusion_matrix=confusion_matrix(y, pr).tolist(), best_val_f1=best, n_test=len(y))
    # ---- Grad-CAM ----
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
    cam = GradCAM(model=model, target_layers=[model.layer4[-1]]); rows = []
    for i, (x, yy, iid) in enumerate(te):
        c = cam(input_tensor=x[None].to(dev), targets=[ClassifierOutputTarget(1)])[0]
        img = cv2.imread(str(te.files[i])); H, W = img.shape[:2]; c = cv2.resize(c, (W, H))
        np.save(out / "cams" / f"{iid}.npy", c.astype(np.float16))
        heat = cv2.applyColorMap((c * 255).astype(np.uint8), cv2.COLORMAP_JET)
        r = dict(image_id=iid, gt_label=int(yy), cls_prob=float(p[i]), cls_pred=int(pr[i]), inside_share=np.nan, area_frac=np.nan,
                 lift=np.nan, pointing_hit=np.nan, peak_xy=json.dumps([int(v) for v in np.unravel_index(c.argmax(), c.shape)[::-1]]))
        ov = cv2.addWeighted(img, 0.55, heat, 0.45, 0)
        mp = Path(a.masks) / f"{iid}.png"
        if yy == 1 and mp.exists():
            gt = cv2.imread(str(mp), 0) > 127; s = c.sum() + 1e-8
            r["inside_share"] = float((c * gt).sum() / s); r["area_frac"] = float(gt.mean()); r["lift"] = r["inside_share"] / max(r["area_frac"], 1e-6)
            dil = cv2.dilate(gt.astype(np.uint8), np.ones((11, 11), np.uint8)) > 0
            py, px = np.unravel_index(c.argmax(), c.shape); r["pointing_hit"] = int(dil[py, px])
            cnts, _ = cv2.findContours(gt.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE); cv2.drawContours(ov, cnts, -1, (0, 255, 0), 2)
        cv2.imwrite(str(out / "overlays" / f"{iid}.jpg"), np.hstack([img, ov]))
        rows.append(r)
    df = pd.DataFrame(rows)
    d = df[df.gt_label == 1]
    df["attention_flag"] = np.select(
        [(df.gt_label == 1) & (df.inside_share >= gc["inside_share_ok"]),
         (df.cls_pred == 1) & (df.gt_label == 1) & (df.inside_share < gc["inside_share_bias"])],
        ["on_defect", "background_bias"], default="partial_or_na")
    df.to_csv(out / "gradcam_test.csv", index=False)
    m.update(mean_inside_share=float(d.inside_share.mean()), median_inside_share=float(d.inside_share.median()),
             mean_area_frac=float(d.area_frac.mean()), mean_lift=float(d.lift.mean()), pointing_game_acc=float(d.pointing_hit.mean()),
             n_on_defect=int((df.attention_flag == "on_defect").sum()), n_background_bias=int((df.attention_flag == "background_bias").sum()))
    (out / "gradcam_metrics.json").write_text(json.dumps(m, indent=2, default=float)); print(json.dumps(m, indent=2, default=float))

if __name__ == "__main__":
    main()
