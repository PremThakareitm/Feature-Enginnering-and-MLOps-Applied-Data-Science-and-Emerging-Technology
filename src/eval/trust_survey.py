"""Analyse REAL user-trust responses (results/survey/responses.csv, written by the dashboard).
Reports mean/std/n per item, overall trust index (mean of 4 items) and Cronbach's alpha.
Refuses to report anything when no responses exist – nothing is simulated."""
import json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[2]; F = ROOT / "results" / "survey" / "responses.csv"
ITEMS = ["understandability", "usefulness", "confidence", "reliability"]
if not F.exists():
    sys.exit("No survey responses yet – collect them via the 'User Trust Survey' dashboard page.")
d = pd.read_csv(F); k = len(ITEMS)
alpha = (k / (k - 1)) * (1 - d[ITEMS].var(ddof=1).sum() / d[ITEMS].sum(axis=1).var(ddof=1)) if len(d) > 1 else None
s = {"n_responses": len(d), "items": d[ITEMS].agg(["mean", "std"]).round(2).to_dict(),
     "trust_index_mean": round(d[ITEMS].mean(axis=1).mean(), 2), "cronbach_alpha": None if alpha is None else round(alpha, 3),
     "by_role": d.groupby("role")[ITEMS].mean().round(2).to_dict(orient="index")}
(F.parent / "survey_summary.json").write_text(json.dumps(s, indent=2)); print(json.dumps(s, indent=2))
