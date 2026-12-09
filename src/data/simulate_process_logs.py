"""SIMULATED process log, one row per MVTec image in split.csv.

!! These values are synthetic. AI4I 2020 is NOT paired with MVTec; no real
sensor reading belongs to any image. Design (all seeded, documented):
1. Baseline: rows bootstrapped from REAL AI4I 'No Failure' rows (air/process
   temperature, rpm, torque, tool wear, machine type) -> realistic ranges and
   correlations. Pressure [bar] ~ N(5.0,0.15); vibration [mm/s] ~ N(2.0,0.3)
   are added because AI4I lacks them (assumed nominal values).
2. Defect signature: for a defective image, with probability p_signature_defect
   the parameters linked to its defect family are shifted (table below).
   Otherwise the row stays nominal -> realistic process-silent defects.
3. Good images get a random excursion with p_spurious_good (false alarms).
4. Gaussian sensor noise + missing values at missing_rate.
The label column is the REAL MVTec image label; only parameters are simulated.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import ROOT, load_config

# defect-type keyword -> {parameter: shift in units of that parameter's nominal std}
FAMILIES = {
    "mechanical": (["broken", "crack", "cut", "bent", "flip", "manipulated", "thread"],
                   {"Torque [Nm]": 2.0, "Vibration [mm/s]": 2.5, "Rotational speed [rpm]": -1.0}),
    "surface":    (["scratch", "hole", "rough"],
                   {"Tool wear [min]": 1.5, "Vibration [mm/s]": 1.5}),
    "contamination": (["contamination", "glue", "liquid", "oil"],
                   {"Pressure [bar]": -2.5, "Process temperature [K]": 1.0}),
    "thermal_visual": (["color", "print", "imprint"],
                   {"Process temperature [K]": 2.0, "Air temperature [K]": 1.5}),
}
SENSORS = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
           "Torque [Nm]", "Tool wear [min]", "Pressure [bar]", "Vibration [mm/s]"]

def family_of(defect_type: str) -> str:
    for fam, (keys, _) in FAMILIES.items():
        if any(k in defect_type for k in keys):
            return fam
    return "none"

def main():
    cfg = load_config(); sc = cfg["process_sim"]; rng = np.random.default_rng(cfg["seed"])
    split = pd.read_csv(ROOT / cfg["outputs"]["split_csv"])
    ai4i = pd.read_csv(ROOT / cfg["ai4i_csv"], encoding="utf-8-sig")
    base = ai4i[ai4i["Failure Type"] == "No Failure"].sample(n=len(split), replace=True,
                                                             random_state=cfg["seed"]).reset_index(drop=True)
    df = pd.DataFrame({"image_id": split.image_id, "category": split.category, "split": split.split,
                       "machine_type": base["Type"]})
    for c in SENSORS[:5]:
        df[c] = base[c].astype(float).values
    df["Pressure [bar]"] = rng.normal(5.0, 0.15, len(df))
    df["Vibration [mm/s]"] = rng.normal(2.0, 0.3, len(df))
    std = {c: df[c].std() for c in SENSORS}
    fam_col, sig_col = [], []
    for i, r in split.iterrows():
        fam = family_of(r.defect_type) if r.label == 1 else "none"
        show = (r.label == 1 and fam != "none" and rng.random() < sc["p_signature_defect"])
        if r.label == 0 and rng.random() < sc["p_spurious_good"]:
            fam, show = rng.choice(list(FAMILIES)), True          # spurious excursion
        if show:
            for c, k in FAMILIES[fam][1].items():
                df.at[i, c] += k * std[c] * rng.uniform(0.7, 1.3)
        fam_col.append(fam if show else "none"); sig_col.append(int(show))
    for c in SENSORS:                                              # sensor noise
        df[c] += rng.normal(0, 0.05 * std[c], len(df))
    df["Tool wear [min]"] = df["Tool wear [min]"].clip(lower=0)
    df["sim_signature_family"] = fam_col     # hidden ground truth of the simulator – NOT a model feature
    df["sim_signature_applied"] = sig_col
    for c in SENSORS:                                              # sensor dropouts
        df.loc[rng.random(len(df)) < sc["missing_rate"], c] = np.nan
    df["label"] = split.label                                      # REAL MVTec label
    df["is_simulated"] = True
    dst = ROOT / cfg["outputs"]["process_logs_csv"]; df.to_csv(dst, index=False)
    print(f"saved {dst.relative_to(ROOT)} {df.shape}; missing={int(df[SENSORS].isna().sum().sum())}")
    print(pd.crosstab(df.label, df.sim_signature_applied, margins=True))

if __name__ == "__main__":
    main()
