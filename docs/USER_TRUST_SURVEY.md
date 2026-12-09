# User Trust Rating – survey template
Collected in the dashboard page **⭐ User Trust Survey** (stored in `results/survey/responses.csv`), analysed with `python src/eval/trust_survey.py` (mean, std, n per item, trust index, Cronbach's α, breakdown by role).
**No responses are pre-filled or simulated.** Report results only after real participants have answered.

Procedure (≈10 min per participant): show Overview → open 3 audit cases (one AGREEMENT, one CONFLICT, one screw background-bias case) → participant rates:

| Item | Statement (1 = strongly disagree … 5 = strongly agree) |
|---|---|
| Understandability | The explanations (heat-map, segmentation, SHAP/LIME) were easy to understand. |
| Usefulness | The explanations helped me judge whether the decision was correct. |
| Confidence | After seeing the evidence I am confident in the system's decision. |
| Reliability | I would rely on this system as a first-line inspector with human audit of conflicts. |
Optional: role (student / faculty / industry), free comment.
Suggested minimum: 8–10 participants; report n and std alongside the mean.

**Results:** _to be filled from `results/survey/survey_summary.json` after collection._
