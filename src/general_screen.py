"""General (zero-shot) defect screening for products the trained models do not cover.

Why: the YOLO / ResNet models were trained on 5 MVTec products under studio lighting.
Any other product (or a web photo of a bottle from another angle) is out of scope for
them. Instead of refusing, the app screens such images with CLIP (ViT-B/32, OpenAI
weights, never fine-tuned here), WinCLIP-style:
  * object name  – typed by the user or picked zero-shot from a product vocabulary
  * image score  – P(anomalous) from prompt ensembles ("a photo of a flawless X" vs
                   "a photo of a damaged/cracked/scratched/rusty… X")
  * heat-map     – the same score on sliding windows (2 scales) -> where the damage is
Threshold and AUROC are calibrated/evaluated by src/eval/eval_general_screen.py on
MVTec categories the trained models never saw, and on real web images.
This is a screening aid with lower, documented accuracy – not a replacement for a
model trained on the product.
"""
from pathlib import Path
import json, cv2, numpy as np

ROOT = Path(__file__).resolve().parents[1]
LOCAL_W = ROOT / "results" / "general" / "clip_vitb32_openai.pt"     # optional offline copy
CALIB = ROOT / "results" / "general" / "calibration.json"
VOCAB = ["bottle", "water bottle", "glass bottle", "screw", "bolt", "nut", "washer", "carpet", "fabric", "textile", "hazelnut",
         "apple", "fruit", "vegetable", "cable", "wire", "capsule", "pill", "tablet", "metal grid", "mesh", "leather", "tile",
         "toothbrush", "transistor", "circuit board", "electronic component", "wood", "zipper", "smartphone", "phone screen",
         "glass", "plate", "cup", "mug", "can", "car", "tire", "wall", "shoe", "box", "bag", "pipe", "gear", "keyboard", "laptop",
         "window", "door", "table", "chair", "bicycle", "egg", "bread", "metal part", "plastic part", "screwdriver", "wrench",
         "hammer", "knife", "spoon", "watch", "ring", "toy", "furniture", "concrete", "road", "metal sheet", "paint", "ceramic"]
NORMAL = ["flawless {}", "perfect {}", "unblemished {}", "{} without flaw", "{} without defect", "{} without damage", "new {}", "intact {}", "good {}"]
ABNORMAL = ["damaged {}", "broken {}", "{} with flaw", "{} with defect", "{} with damage", "cracked {}", "scratched {}", "rusty {}",
            "dented {}", "torn {}", "rotten {}", "stained {}", "chipped {}", "corroded {}"]
TEMPLATES = ["a photo of a {}.", "a close-up photo of a {}.", "a cropped photo of the {}.", "a bright photo of a {}.",
             "a photo of the {} for visual inspection.", "a blurry photo of a {}."]

class GeneralScreener:
    def __init__(self):
        import open_clip, torch
        self.torch = torch
        if LOCAL_W.exists():
            self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
            self.model.load_state_dict(torch.load(LOCAL_W, map_location="cpu", weights_only=True))
        else:
            self.model, _, self.pre = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")   # downloads once
        self.model.eval(); self.tok = open_clip.get_tokenizer("ViT-B-32"); self._cache = {}
        self.calib = json.loads(CALIB.read_text()) if CALIB.exists() else {"threshold": 0.5, "uncertain_band": 0.05}
        self.vocab_f = self._text([f"a photo of a {v}." for v in VOCAB])

    def _text(self, prompts):
        with self.torch.no_grad():
            f = self.model.encode_text(self.tok(prompts)).float()
        return f / f.norm(dim=-1, keepdim=True)

    def _state_feats(self, obj):
        if obj not in self._cache:
            fs = []
            for states in (NORMAL, ABNORMAL):
                f = self._text([t.format(s.format(obj)) for s in states for t in TEMPLATES]).mean(0)
                fs.append(f / f.norm())
            self._cache[obj] = self.torch.stack(fs)                                   # [2, 512]
        return self._cache[obj]

    def _img(self, crops):
        from PIL import Image
        x = self.torch.stack([self.pre(Image.fromarray(c)) for c in crops])
        with self.torch.no_grad():
            f = self.model.encode_image(x).float()
        return f / f.norm(dim=-1, keepdim=True)

    def name(self, rgb):
        p = (100 * self._img([rgb]) @ self.vocab_f.T).softmax(-1)[0]
        i = int(p.argmax()); return VOCAB[i], float(p[i])

    def anomaly(self, feats, obj):
        return (100 * feats @ self._state_feats(obj).T).softmax(-1)[:, 1].numpy()     # P(abnormal) per row

    def screen(self, rgb, obj=None, heatmap=True):
        img = cv2.resize(rgb, (448, 448), interpolation=cv2.INTER_AREA)
        if not obj: obj, obj_conf = self.name(img)
        else: obj_conf = None
        score = float(self.anomaly(self._img([img]), obj)[0])
        if not heatmap: return dict(object=obj, object_conf=obj_conf, score=score)
        heat = np.zeros((448, 448), np.float32); cnt = np.zeros_like(heat); boxes = []
        for win, step in ((224, 112), (160, 72)):                                       # 3x3 + 5x5 windows
            for y in range(0, 448 - win + 1, step):
                for x in range(0, 448 - win + 1, step): boxes.append((x, y, win))
        s = self.anomaly(self._img([img[y:y + w, x:x + w] for x, y, w in boxes]), obj)
        for (x, y, w), v in zip(boxes, s): heat[y:y + w, x:x + w] += v; cnt[y:y + w, x:x + w] += 1
        heat = heat / np.maximum(cnt, 1)
        thr0 = self.calib["threshold"]
        hn = np.clip((heat - (thr0 - 0.25)) / (1 - (thr0 - 0.25)), 0, 1)   # absolute scale: blue = below threshold, red = clearly damaged
        thr, band = thr0, self.calib["uncertain_band"]
        decision = "DEFECTIVE" if score >= thr + band else ("NORMAL" if score < thr - band else "UNCERTAIN")
        big = cv2.resize(hn, (640, 640)); im640 = cv2.resize(rgb, (640, 640), interpolation=cv2.INTER_AREA)
        overlay = cv2.addWeighted(im640, 0.55, cv2.applyColorMap((big * 255).astype(np.uint8), cv2.COLORMAP_JET)[..., ::-1], 0.45, 0)
        yx = np.unravel_index(int(big.argmax()), big.shape)
        return dict(object=obj, object_conf=obj_conf, score=score, threshold=thr, band=band, decision=decision,
                    heat=big, overlay=overlay, peak_xy=(int(yx[1]), int(yx[0])), calib=self.calib)
