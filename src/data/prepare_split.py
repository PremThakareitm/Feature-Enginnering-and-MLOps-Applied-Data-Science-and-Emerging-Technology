"""Build a reproducible, stratified train/val/test split over MVTec AD.

Why a re-split: MVTec `train/` contains only defect-free images, so supervised
segmentation/classification needs defective images from `test/`. We split
`test/` (stratified by category+defect type) and add a fixed sample of
`train/good` to the training pool. Each image appears in exactly one split.
Output: data/processed/split.csv
"""
import sys
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config, set_seed

def collect(cfg) -> pd.DataFrame:
    rows, root = [], ROOT / cfg["dataset_root"]
    for cat in cfg["categories"]:
        for p in sorted((root / cat / "test").glob("*/*.png")):
            dtype = p.parent.name
            mask = root / cat / "ground_truth" / dtype / f"{p.stem}_mask.png"
            rows.append(dict(category=cat, defect_type=dtype, label=int(dtype != "good"), source="mvtec_test",
                             img_path=str(p.relative_to(ROOT)),
                             mask_path=str(mask.relative_to(ROOT)) if dtype != "good" else ""))
    df = pd.DataFrame(rows)
    missing = [m for m in df.mask_path if m and not (ROOT / m).exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} masks missing, e.g. {missing[0]}")
    return df

def main():
    cfg = load_config(); seed = cfg["seed"]; set_seed(seed)
    r = cfg["split"]["ratios"]
    df = collect(cfg)
    strat = df.category + "/" + df.defect_type
    tr, rest = train_test_split(df, test_size=r["val"] + r["test"], stratify=strat, random_state=seed)
    va, te = train_test_split(rest, test_size=r["test"] / (r["val"] + r["test"]),
                              stratify=rest.category + "/" + rest.defect_type, random_state=seed)
    tr, va, te = tr.assign(split="train"), va.assign(split="val"), te.assign(split="test")
    # extra defect-free training images from MVTec train/good (never in val/test)
    extra, n = [], cfg["split"]["extra_train_good_per_category"]
    for cat in cfg["categories"]:
        goods = sorted((ROOT / cfg["dataset_root"] / cat / "train" / "good").glob("*.png"))
        pick = pd.Series(goods).sample(n=min(n, len(goods)), random_state=seed)
        extra += [dict(category=cat, defect_type="good", label=0, source="mvtec_train", split="train",
                       img_path=str(p.relative_to(ROOT)), mask_path="") for p in pick]
    out = pd.concat([tr, va, te, pd.DataFrame(extra)], ignore_index=True)
    out.insert(0, "image_id", out.apply(lambda x: f"{x.category}_{x.source.split('_')[1]}_{x.defect_type}_{Path(x.img_path).stem}", axis=1))
    assert out.image_id.is_unique and out.img_path.is_unique, "leakage/duplicate check failed"
    dst = ROOT / cfg["outputs"]["split_csv"]; dst.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(dst, index=False)
    print(f"saved {dst.relative_to(ROOT)} ({len(out)} rows)")
    print(pd.crosstab([out.category], [out.split, out.label]))

if __name__ == "__main__":
    main()
