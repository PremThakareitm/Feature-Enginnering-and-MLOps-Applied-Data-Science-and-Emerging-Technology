"""Classifier v2 – fixes shortcut learning found by the live hold-out check.

v1 (ResNet-18, 651 training images incl. only 60 good screws) rejected 32/40 UNSEEN good
screws. v2 keeps the same split protocol but adds every unused MVTec train/good image
(except the first n_heldout_good per category, reserved for the live check) and uses
rotation augmentation so object pose cannot be used as a shortcut.
CPU-friendly: images cached at 256 px; training is resumable in chunks
(python ... train  [repeat until 'done']; then python ... eval).
Init: v1 weights (ImageNet-pretrained then fine-tuned) – no internet download needed.
"""
import json, sys, time
from pathlib import Path
import cv2, numpy as np, pandas as pd, torch, torch.nn as nn
from torchvision import models, transforms
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config, set_seed
CACHE = Path.home() / "ei_cache"; OUT = ROOT / "results" / "classifier_v2"; MEAN, STD = [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]

def build_cache(cfg):
    split = pd.read_csv(ROOT / cfg["outputs"]["split_csv"]); used = set(split.img_path); n_hold = cfg["ood"]["n_heldout_good"]
    rows = [(str(ROOT / "data/processed/yolo/images" / r.split / f"{r.image_id}.png"), r.label, r.split, r.category, r.image_id) for r in split.itertuples()]
    for c in cfg["categories"]:
        unused = [f for f in sorted((ROOT / "dataset" / c / "train" / "good").glob("*.png")) if str(f.relative_to(ROOT)) not in used]
        rows += [(str(f), 0, "train_extra", c, f"{c}_traingood_{f.stem}") for f in unused[n_hold:]]   # first n_hold reserved
    CACHE.mkdir(exist_ok=True); X = np.zeros((len(rows), 256, 256, 3), np.uint8)
    for i, (p, *_ ) in enumerate(rows):
        im = cv2.imread(p, cv2.IMREAD_COLOR)
        if "processed" not in p: im = cv2.resize(im, (640, 640), interpolation=cv2.INTER_AREA)   # same path as pipeline
        X[i] = cv2.cvtColor(cv2.resize(im, (256, 256), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    np.save(CACHE / "X.npy", X); pd.DataFrame(rows, columns=["path", "label", "split", "category", "image_id"]).to_csv(CACHE / "meta.csv", index=False)
    print("cache", X.shape, pd.DataFrame(rows, columns=["p", "label", "split", "c", "i"]).groupby(["split", "label"]).size().to_dict())

def tf(train, size):
    aug = [transforms.RandomRotation(180), transforms.RandomHorizontalFlip(), transforms.RandomVerticalFlip(), transforms.ColorJitter(0.15, 0.15)] if train else []
    return transforms.Compose([transforms.ToPILImage(), *aug, transforms.Resize((size, size)), transforms.ToTensor(), transforms.Normalize(MEAN, STD)])

def model_v1():
    m = models.resnet18(weights=None); m.fc = nn.Linear(512, 2)
    m.load_state_dict(torch.load(ROOT / "results/gradcam/resnet18_best.pt", map_location="cpu", weights_only=True)); return m

def train_chunk(cfg, budget=110):
    c2 = cfg["classifier_v2"]; X = np.load(CACHE / "X.npy", mmap_mode="r"); meta = pd.read_csv(CACHE / "meta.csv")
    tr = np.where(meta.split.isin(["train", "train_extra"]))[0]; y = meta.label.values; OUT.mkdir(parents=True, exist_ok=True)
    ck = CACHE / "ckpt.pt"; m = model_v1(); opt = torch.optim.AdamW(m.parameters(), lr=c2["lr"], weight_decay=1e-4)
    st = {"epoch": 0, "pos": 0, "perm": np.random.default_rng(cfg["seed"]).permutation(tr).tolist(), "log": []}
    if ck.exists():
        s = torch.load(ck, weights_only=False); m.load_state_dict(s["model"]); opt.load_state_dict(s["opt"]); st = s["state"]
    if st["epoch"] >= c2["epochs"]: print("done"); return
    torch.set_num_threads(4); set_seed(cfg["seed"] + st["epoch"] * 1000 + st["pos"])
    w = torch.tensor([1.0, (y[tr] == 0).sum() / (y[tr] == 1).sum()], dtype=torch.float); lossf = nn.CrossEntropyLoss(weight=w)
    T = tf(True, c2["img_size"]); m.train(); t0 = time.time(); seen = 0
    while time.time() - t0 < budget:
        idx = st["perm"][st["pos"]: st["pos"] + c2["batch"]]
        xb = torch.stack([T(X[i]) for i in idx]); yb = torch.tensor(y[idx])
        opt.zero_grad(); l = lossf(m(xb), yb); l.backward(); opt.step(); st["pos"] += len(idx); seen += len(idx)
        if st["pos"] >= len(st["perm"]):
            st["log"].append({"epoch": st["epoch"] + 1, "last_batch_loss": float(l)}); st["epoch"] += 1; st["pos"] = 0
            st["perm"] = np.random.default_rng(cfg["seed"] + st["epoch"]).permutation(tr).tolist()
            if st["epoch"] >= c2["epochs"]: break
    torch.save({"model": m.state_dict(), "opt": opt.state_dict(), "state": st}, CACHE / "ckpt.tmp")
    import os; os.replace(CACHE / "ckpt.tmp", ck)   # atomic: an interrupted save never corrupts the checkpoint
    print(f"epoch {st['epoch']}/{c2['epochs']} pos {st['pos']}/{len(tr)} seen {seen} in {time.time()-t0:.0f}s loss {float(l):.3f}")

def evaluate(cfg):
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score, confusion_matrix
    c2 = cfg["classifier_v2"]; X = np.load(CACHE / "X.npy", mmap_mode="r"); meta = pd.read_csv(CACHE / "meta.csv")
    s = torch.load(CACHE / "ckpt.pt", weights_only=False); m = model_v1(); m.load_state_dict(s["model"]); m.eval(); T = tf(False, c2["img_size"])
    res = {"train_log": s["state"]["log"], "n_train": int(meta.split.isin(["train", "train_extra"]).sum())}
    for sp in ("val", "test"):
        ii = np.where(meta.split == sp)[0]
        with torch.no_grad(): p = torch.cat([torch.softmax(m(torch.stack([T(X[i]) for i in ii[k:k+32]])), 1)[:, 1] for k in range(0, len(ii), 32)]).numpy()
        yy = meta.label.values[ii]; pr = (p >= .5).astype(int)
        res[sp] = dict(accuracy=accuracy_score(yy, pr), precision=precision_score(yy, pr), recall=recall_score(yy, pr), f1=f1_score(yy, pr),
                       roc_auc=roc_auc_score(yy, p), confusion_matrix=confusion_matrix(yy, pr).tolist())
    torch.save(m.state_dict(), OUT / "resnet18_v2.pt"); (OUT / "metrics.json").write_text(json.dumps(res, indent=2, default=float)); print(json.dumps({k: res[k] for k in ("val", "test")}, indent=1, default=float))

if __name__ == "__main__":
    cfg = load_config(); {"cache": build_cache, "train": train_chunk, "eval": evaluate}[sys.argv[1]](cfg)
