"""Convert MVTec binary masks to Ultralytics YOLO-seg format.

- One class: 0 = defect. Defect-free images get empty label files (negatives).
- Each connected component of a mask becomes one instance polygon,
  coordinates normalised to [0,1]. Images resized to `yolo.imgsz` to keep
  the dataset small (polygons are normalised, so resolution-independent).
- Grayscale images are written as 3-channel.
"""
import sys
from pathlib import Path
import cv2, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config

def mask_to_polygons(mask, min_area):
    h, w = mask.shape
    cnts, _ = cv2.findContours((mask > 127).astype("uint8"), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polys = []
    for c in cnts:
        if cv2.contourArea(c) < min_area or len(c) < 3:
            continue
        c = cv2.approxPolyDP(c, 1.0, True).reshape(-1, 2)
        if len(c) >= 3:
            polys.append([(x / w, y / h) for x, y in c])
    return polys

def main(split_csv=None, out_dir=None):
    cfg = load_config(); yc = cfg["yolo"]
    df = pd.read_csv(ROOT / (split_csv or cfg["outputs"]["split_csv"])).fillna("")
    out = ROOT / (out_dir or cfg["outputs"]["yolo_dir"])
    stats = {"images": 0, "instances": 0, "empty_defect_masks": 0}
    for r in df.itertuples():
        img = cv2.imread(str(ROOT / r.img_path), cv2.IMREAD_COLOR)  # forces 3-channel
        if img is None:
            print("WARN unreadable", r.img_path); continue
        polys = []
        if r.mask_path:
            m = cv2.imread(str(ROOT / r.mask_path), cv2.IMREAD_GRAYSCALE)
            polys = mask_to_polygons(m, yc["min_component_area_px"])
            stats["empty_defect_masks"] += int(not polys)
        (out / "images" / r.split).mkdir(parents=True, exist_ok=True)
        (out / "labels" / r.split).mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out / "images" / r.split / f"{r.image_id}.png"),
                    cv2.resize(img, (yc["imgsz"], yc["imgsz"]), interpolation=cv2.INTER_AREA))
        with open(out / "labels" / r.split / f"{r.image_id}.txt", "w") as f:
            for p in polys:
                f.write("0 " + " ".join(f"{x:.6f} {y:.6f}" for x, y in p) + "\n")
        stats["images"] += 1; stats["instances"] += len(polys)
    (out / "data.yaml").write_text(
        f"path: {out.resolve()}\ntrain: images/train\nval: images/val\ntest: images/test\nnames:\n  0: defect\n")
    print(stats)

if __name__ == "__main__":
    main()
