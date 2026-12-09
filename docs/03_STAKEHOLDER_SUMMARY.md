# Deliverable 3 – Stakeholder Summary (non-technical)

## What the system does
ExplainInspect AI looks at a photo of a product (bottle, carpet, hazelnut, metal nut, screw) and decides **accept** or **reject**. For every rejection it also shows **where** the fault is, **why** the AI thinks so, and whether the **machine settings** recorded for that item tell the same story.

## How it decides
1. **A defect finder (YOLO)** draws an outline around anything that looks like damage.
2. **A second checker (image classifier)** gives a yes/no score, and a **heat-map (Grad-CAM)** shows which part of the photo that score was based on.
3. **A process model** looks at the machine readings for the item (temperature, speed, torque, tool wear, pressure, vibration) and says how likely they are to produce a bad part. **SHAP** and **LIME** list which readings pushed it towards "bad".
4. **A consistency check** compares the photo evidence with the machine evidence: *agree*, *conflict*, or *not enough evidence*.

## Why a product is rejected
A product is rejected if either image model finds a defect. In the test (117 new photos) the system rejected every truly defective item (**0 defective items let through**) and wrongly rejected **2 of 31** good items. The outline found the fault on 77 of 86 defective items; the other 9 (mostly screws) were rejected without a clear outline.

**For newly uploaded photos** the system gives one of four answers: **NORMAL**, **DEFECTIVE** (only when it can show where the defect is), **NEEDS REVIEW** (it is suspicious but cannot point to a defect – a person checks; this happens mainly for screws), or **OUT OF SCOPE** (it does not recognise the product, e.g. a screwdriver, and refuses to judge). On 200 good parts it had never seen, it accepted 82 %, sent 16 % (screws) to review and wrongly rejected 1.5 %.

**For any other product** (e.g. a water bottle or a phone photo from the web) the app no longer just refuses: a general-purpose AI that understands images and words screens it for visible damage and shows where. It is less accurate than the trained models (on 58 real web photos it rejected no good item and caught 18 of 31 damaged ones, with 7 marked uncertain), so treat it as a first look, not a verdict.

## How the explanations help auditors
- Each decision comes with a downloadable **audit report**: photo, outline, heat-map, machine readings, the readings that mattered most, the consistency verdict and a recommendation.
- When photo and machine evidence **agree** (26 test cases – all of them correct), the decision can be accepted with confidence.
- When they **conflict** (8 cases) the item is **held for a person to check**. In most of these, the photo shows a real defect that left no trace in the machine readings – exactly the case a human should look at.
- When evidence is **unclear** (83 cases) the system says so instead of pretending.

## What we learned
- The AI is accurate, but its heat-map is often **not on the defect** (on average only about 15 % of its attention). For **screws** it is right while looking almost entirely elsewhere – it may be using a shortcut. This is why we do not rely on accuracy alone.
- SAM (a general "cut-out anything" tool) did not beat the dedicated defect finder and is about 29 times slower, so it is used only for optional offline review.

## Limitations (please read)
1. **Machine readings linked to photos are simulated.** The photo dataset has no real machine logs, so we generated realistic ones. Agreement between photo and machine evidence therefore shows the method works, **not** that a machine setting caused a defect.
2. Tested on 5 product types from one public dataset under studio lighting; a real factory needs re-training and re-validation.
3. Heat-maps and SHAP/LIME describe what the model did, not the physical truth.
4. Large models (SAM) need a GPU; the deployed dashboard uses saved results and lightweight models.

## Bottom line
Use the system as a **first-line inspector with mandatory human review of conflicts and screw rejections**, not as a fully automatic judge.
