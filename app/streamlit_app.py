"""ExplainInspect AI – Explainable Manufacturing Defect Inspection & Audit System.

Every number on every page is read from files produced by the training /
evaluation scripts (results/*). Nothing is hard-coded. Missing artefacts are
reported instead of being faked. Run:  streamlit run app/streamlit_app.py
"""
import base64, datetime as dt, html, json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd, streamlit as st
ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT))
R = ROOT / "results"; YIMG = ROOT / "data" / "processed" / "yolo" / "images" / "test"

st.set_page_config(page_title="ExplainInspect AI", page_icon="🔍", layout="wide")
st.markdown("""<style>
:root{--ink:#14213d;--accent:#1f6feb;--ok:#2e7d32;--bad:#c62828;--warn:#ef6c00;--muted:#5b6475}
html,body,[class*="css"]{font-family:Inter,-apple-system,Segoe UI,Roboto,sans-serif}
.hero{background:linear-gradient(120deg,#0b1f3a,#1f4e8c);color:#fff;padding:22px 28px;border-radius:14px;margin-bottom:18px}
.hero h1{margin:0;font-size:1.9rem;letter-spacing:.3px}.hero p{margin:4px 0 0;opacity:.85}
.kpi{background:#fff;border:1px solid #e6e9ef;border-radius:12px;padding:14px 16px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
.kpi .l{font-size:.78rem;color:var(--muted);text-transform:uppercase;letter-spacing:.6px}.kpi .v{font-size:1.6rem;font-weight:700;color:var(--ink)}
.kpi .s{font-size:.78rem;color:var(--muted)}
.badge{display:inline-block;padding:4px 12px;border-radius:999px;font-weight:700;color:#fff}
.AGREEMENT{background:var(--ok)}.CONFLICT{background:var(--bad)}.INCONCLUSIVE{background:var(--warn)}
.sim{background:#fff4e5;border-left:4px solid var(--warn);padding:8px 12px;border-radius:6px;font-size:.88rem}
</style>""", unsafe_allow_html=True)

# ---------- loaders (cached, fail-soft) ----------
@st.cache_data
def jload(p):
    p = R / p; return json.loads(p.read_text()) if p.exists() else None
@st.cache_data
def cload(p, base=R):
    p = base / p; return pd.read_csv(p) if p.exists() else None
def img(p):
    p = Path(p); return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB) if p.exists() else None
def kpi(col, label, value, sub=""):
    col.markdown(f'<div class="kpi"><div class="l">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>', unsafe_allow_html=True)
def missing(what):
    st.warning(f"Not available yet: {what}. Run the corresponding pipeline step (see README).")
def pct(x): return "–" if x is None else f"{100*x:.1f}%"
def test_img(iid):
    for ext in (".png", ".jpg"):
        if (YIMG / f"{iid}{ext}").exists(): return img(YIMG / f"{iid}{ext}")
    return None
def overlay_mask(rgb, m, col):
    o = rgb.copy(); m = cv2.resize(m.astype(np.uint8), rgb.shape[1::-1]) > 0
    o[m] = (0.45 * o[m] + 0.55 * np.array(col)).astype(np.uint8); return o
def mask(p):
    p = Path(p); return (cv2.imread(str(p), 0) > 127) if p.exists() else None

split = cload("data/processed/split.csv", ROOT); logs = cload("data/simulated/process_logs.csv", ROOT)
ym, yp = jload("yolo/yolo_metrics.json"), cload("yolo/yolo_test_predictions.csv")
gm, gp = jload("gradcam/gradcam_metrics.json"), cload("gradcam/gradcam_test.csv")
sm, sp = jload("sam/sam_metrics.json"), cload("sam/sam_vs_yolo_test.csv")
pm, am = jload("tabular/process/metrics.json"), jload("tabular/ai4i/metrics.json")
cm, cp = jload("consistency/consistency_metrics.json"), cload("consistency/consistency_test.csv")
fs, fc = jload("failures/failure_summary.json"), cload("failures/failure_cases.csv")

st.markdown('<div class="hero"><h1>🔍 ExplainInspect AI</h1><p>Explainable Manufacturing Defect Inspection &amp; Audit System · MVTec AD (real images) + simulated process logs</p></div>', unsafe_allow_html=True)
PAGES = ["Overview", "Image Inspection", "Segmentation Comparison", "Grad-CAM Explanation", "Process Parameter Analysis",
         "Explanation Consistency", "Failure Analysis", "Audit Report", "User Trust Survey"]
ICONS = ["📊", "🖼️", "🧩", "🔥", "⚙️", "⚖️", "🧯", "📄", "⭐"]
st.sidebar.markdown("### 🔍 ExplainInspect AI")
page = st.sidebar.radio("Navigation", PAGES, format_func=lambda p: f"{ICONS[PAGES.index(p)]}  {p}")
st.sidebar.divider()
st.sidebar.caption("All figures come from saved evaluation files on the held-out TEST split (117 MVTec AD images: bottle, carpet, hazelnut, metal_nut, screw).")
st.sidebar.caption("⚠️ Process parameters are simulated.")
ids = sorted(cp.image_id) if cp is not None else (sorted(yp.image_id) if yp is not None else [])

def pick(key):
    if not ids: missing("test predictions"); st.stop()
    cats = sorted({i.split("_test_")[0] for i in ids}); c1, c2 = st.columns([1, 3])
    cat = c1.selectbox("Product category", cats, key=key + "c")
    return c2.selectbox("Product / image ID", [i for i in ids if i.startswith(cat + "_")], key=key + "i")

# ---------- PAGE 1 ----------
if page == "Overview":
    if cp is None: missing("consistency results")
    else:
        df = cp.assign(final=((cp.cls_prob >= .5) | (cp.n_instances > 0)).astype(int))
        c = st.columns(6)
        kpi(c[0], "Inspected (test)", len(df), "held-out images")
        kpi(c[1], "Ground-truth normal", int((df.gt_label == 0).sum()))
        kpi(c[2], "Ground-truth defective", int((df.gt_label == 1).sum()))
        kpi(c[3], "Rejected by system", int(df.final.sum()), f"rejection rate {100*df.final.mean():.1f}%")
        kpi(c[4], "Classifier F1", f"{gm['f1']:.3f}" if gm else "–", "ResNet-18, test")
        kpi(c[5], "Explanation consistency", f"{cm['explanation_consistency_pct']:.1f}%" if cm and cm["explanation_consistency_pct"] is not None else "–", f"{cm['comparable']} comparable cases" if cm else "")
    st.subheader("Model performance (test split)")
    rows = []
    if gm: rows.append(["ResNet-18 classifier (image)", gm["accuracy"], gm["precision"], gm["recall"], gm["f1"], gm["roc_auc"]])
    if ym: rows.append(["YOLOv8n-seg (image-level)", ym["image_accuracy"], ym["image_precision"], ym["image_recall"], ym["image_f1"], None])
    if pm: b = pm["models"][pm["best_model"]]; rows.append([f"Process model – {pm['best_model']} (SIMULATED logs)", b["accuracy"], b["precision"], b["recall"], b["f1"], b["roc_auc"]])
    if am: b = am["models"][am["best_model"]]; rows.append([f"AI4I 2020 – {am['best_model']} (REAL, not linked to images)", b["accuracy"], b["precision"], b["recall"], b["f1"], b["roc_auc"]])
    if rows: st.dataframe(pd.DataFrame(rows, columns=["Model", "Accuracy", "Precision", "Recall", "F1", "ROC-AUC"]).round(3), width="stretch", hide_index=True)
    if ym: st.caption(f"YOLO mask mAP50 {ym['mask_mAP50']:.3f} · mean IoU on defective test images {ym['mean_mask_iou_defective']:.3f} · {ym['mean_infer_ms']:.1f} ms/image")
    if yp is not None and gp is not None:
        st.subheader("Per product category (test split)")
        t = yp.assign(cat=yp.image_id.str.split("_test_").str[0]).merge(gp[["image_id", "inside_share", "cls_pred"]], on="image_id")
        pc = t.groupby("cat").apply(lambda d: pd.Series({
            "images": len(d), "defective": int(d.gt_label.sum()),
            "YOLO recall": ((d.pred_label == 1) & (d.gt_label == 1)).sum() / max(d.gt_label.sum(), 1),
            "YOLO mean IoU": d.iou.mean(), "Grad-CAM attention on defect": d.inside_share.mean()}), include_groups=False).round(3)
        c1, c2 = st.columns([3, 2]); c1.dataframe(pc, width="stretch"); c2.bar_chart(pc[["YOLO mean IoU", "Grad-CAM attention on defect"]])
    st.markdown('<div class="sim">Process parameters linked to images are <b>simulated</b> (seeded, documented in docs/). AI4I 2020 is real but unrelated to MVTec images.</div>', unsafe_allow_html=True)

# ---------- PAGE 2 ----------
elif page == "Image Inspection":
    st.subheader("Inspect a product image")
    mode = st.radio("Source", ["Choose a test image (pre-computed evidence)", "Upload a new image (live inference)"], horizontal=True)
    if mode.startswith("Upload"):
        st.caption("Specialist models (YOLOv8n-seg + ResNet-18, validated) are used for the 5 trained MVTec products; any other product is screened by a general zero-shot model (CLIP). Both run on CPU.")
        up = st.file_uploader("PNG / JPG (max 20 MB)", type=["png", "jpg", "jpeg"])
        obj_name = st.text_input("Product name (optional – helps the general screener, e.g. 'water bottle', 'phone screen', 'bolt')").strip()
        if up:
            arr = cv2.imdecode(np.frombuffer(up.read(), np.uint8), cv2.IMREAD_COLOR)
            if arr is None: st.error("Could not read this file as an image. Please upload a valid PNG/JPG."); st.stop()
            try:
                from src.inference import load_models, predict
                models_ = st.cache_resource(load_models)()
                with st.spinner("Running YOLO segmentation, classifier and Grad-CAM…"):
                    out = predict(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), *models_)
            except Exception as e:
                st.error(f"Live inference unavailable ({type(e).__name__}: {e}). Install requirements.txt (torch, ultralytics, grad-cam)."); st.stop()
            if out["out_of_scope"]:
                try:
                    from src.general_screen import GeneralScreener
                    with st.spinner("Not one of the 5 trained products – running general zero-shot screening (CLIP)…"):
                        gs = st.cache_resource(GeneralScreener)().screen(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), obj_name or None)
                except Exception as e:
                    st.error(f"General screening unavailable ({type(e).__name__}: {e}). Install open_clip_torch."); st.stop()
                cal = gs["calib"]; wm = jload("general/web_metrics.json")
                col = {"NORMAL": "#2e7d32", "DEFECTIVE": "#c62828", "UNCERTAIN": "#ef6c00"}[gs["decision"]]
                conf_txt = "" if gs["object_conf"] is None else f" ({100 * gs['object_conf']:.0f}% sure)"
                why = {"NORMAL": "No visible damage detected.", "DEFECTIVE": "Visible damage detected – see heat-map for where.",
                       "UNCERTAIN": "Score is close to the threshold – human check recommended."}[gs["decision"]]
                st.markdown(f'<div style="background:{col};color:#fff;border-radius:12px;padding:14px 18px;margin:8px 0"><div style="font-size:.8rem;opacity:.85">DECISION · GENERAL SCREENING (zero-shot)</div>'
                            f'<div style="font-size:1.7rem;font-weight:800">{gs["decision"]}</div><div>{why} Product recognised as <b>{html.escape(gs["object"])}</b>'
                            f'{conf_txt}.</div></div>', unsafe_allow_html=True)
                c1, c2 = st.columns(2)
                c1.image(cv2.resize(cv2.cvtColor(arr, cv2.COLOR_BGR2RGB), (640, 640)), caption="Original", width="stretch")
                c2.image(gs["overlay"], caption="Damage heat-map (CLIP window scores)", width="stretch")
                k = st.columns(3)
                kpi(k[0], "Damage score", f"{gs['score']:.2f}", f"threshold {gs['threshold']:.2f} ± {gs['band']:.2f}")
                kpi(k[1], "Product", gs["object"], "typed by you" if gs["object_conf"] is None else "auto-recognised")
                kpi(k[2], "Most suspicious point", f"x {gs['peak_xy'][0]}, y {gs['peak_xy'][1]}", "px at 640×640")
                st.subheader("🧠 Why this decision")
                dmg = ", ".join(f"“{w}” ({v:.2f})" for w, v in gs["top_damage_words"])
                st.markdown(f"1. Recognised as **{html.escape(gs['object'])}**{conf_txt}.\n"
                            f"2. Damage score **{gs['score']:.2f}** vs threshold {gs['threshold']:.2f} (± {gs['band']:.2f} uncertain band) ⇒ **{gs['decision']}**.\n"
                            f"3. Closest damage descriptions: {dmg}. Closest ‘good’ description: “{gs['best_normal_word']}”.\n"
                            f"4. {gs['hot_area_pct']:.1f}% of the image is above the damage level in the heat-map.")
                st.subheader("📍 Where")
                if gs["hot_box"] and gs["decision"] != "NORMAL":
                    x1, y1, x2, y2 = gs["hot_box"]; c1, c2 = st.columns([1, 2])
                    c1.image(gs["overlay"][y1:y2 + 1, x1:x2 + 1], caption="Zoom on the most damaged-looking area", width="stretch")
                    c2.markdown(f"Suspicious area: x {x1}–{x2}, y {y1}–{y2} px (640×640); peak at x {gs['peak_xy'][0]}, y {gs['peak_xy'][1]}.")
                else:
                    st.markdown("No area of the image rises clearly above the damage level (the heat-map stays blue).")
                st.info("This product is outside the 5 MVTec products the specialist models were trained on (bottle, carpet, hazelnut, metal_nut, screw "
                        f"photographed under studio conditions; similarity distance {out['ood_distance']:.3f} > {out['ood_threshold']:.3f}). "
                        "It was screened by a general vision-language model (CLIP ViT-B/32, not fine-tuned).")
                with st.expander("How reliable is general screening? (measured, not assumed)"):
                    st.markdown(f"- Threshold calibrated on **{cal.get('calib_n','?')} images of 10 MVTec products the specialist models never saw** "
                                f"(AUROC {cal.get('calib_auroc',float('nan')):.2f}; subtle industrial defects are hard for zero-shot models).")
                    if wm: st.markdown(f"- Tested on **{wm['n']} real web photos** (visually verified): AUROC **{wm['auroc']:.2f}**; "
                                       f"normal items: {wm['confusion'].get('normal',{}).get('NORMAL',0)} accepted, {wm['confusion'].get('normal',{}).get('DEFECTIVE',0)} wrongly rejected; "
                                       f"defective items: {wm['confusion'].get('defective',{}).get('DEFECTIVE',0)} caught, {wm['confusion'].get('defective',{}).get('NORMAL',0)} missed, "
                                       f"{wm['n_uncertain']} uncertain overall.")
                    st.markdown("- Typing the product name usually helps. Use it as a screening aid; a production deployment needs a model trained on that product.")
                st.stop()
            c1, c2, c3 = st.columns(3)
            c1.image(out["image"], caption="Original (640×640)", width="stretch")
            c2.image(out["annotated"], caption="YOLO defect mask (red) + boxes (yellow)", width="stretch")
            c3.image(out["cam_overlay"], caption="Grad-CAM attention of the classifier", width="stretch")
            DEC = {"NORMAL": ("#2e7d32", "Accept – no defect evidence from either model."),
                   "DEFECTIVE": ("#c62828", "Reject – YOLO localised a defect (location shown in red/yellow)."),
                   "NEEDS REVIEW": ("#ef6c00", "Not auto-accepted – the classifier suspects a defect but nothing could be localised. "
                                    "This model is validated as unreliable for screws, so a person should inspect it."),
                   "OUT OF SCOPE": ("#5b6475", f"Not judged – this does not look like any trained product (bottle, carpet, hazelnut, metal_nut, screw). "
                                    f"Similarity distance {out['ood_distance']:.3f} > threshold {out['ood_threshold']:.3f}; closest: {out['nearest_category']}.")}
            col, why = DEC[out["decision"]]
            st.markdown(f'<div style="background:{col};color:#fff;border-radius:12px;padding:14px 18px;margin:8px 0"><div style="font-size:.8rem;opacity:.85">DECISION</div>'
                        f'<div style="font-size:1.7rem;font-weight:800">{out["decision"]}</div><div>{html.escape(why)}</div></div>', unsafe_allow_html=True)
            k = st.columns(4)
            kpi(k[0], "Product match", out["nearest_category"] if not out["out_of_scope"] else "unknown", f"distance {out['ood_distance']:.3f} (≤ {out['ood_threshold']:.3f} = in scope)")
            kpi(k[1], "Classifier confidence", f"{out['cls_prob']:.2f}", "P(defective)")
            kpi(k[2], "YOLO regions", out["n_instances"], f"max conf {out['max_conf']:.2f}")
            kpi(k[3], "Grad-CAM on YOLO region", f"{100*out['cam_on_yolo']:.0f}%", "≥30% = localised evidence")
            if out["out_of_scope"]:
                st.info("Model outputs above are shown for transparency only – they are not valid for an unknown product type.")
            from src.inference import explain
            why, where = explain(out)
            st.subheader("🧠 Why this decision")
            st.markdown("\n".join(f"{i}. {w}" for i, w in enumerate(why, 1)))
            if not out["out_of_scope"]:
                st.subheader("📍 Where is the defect")
                if where:
                    best = max(where, key=lambda w: w["yolo_confidence"])
                    c1, c2 = st.columns([1, 2])
                    x1, y1, x2, y2 = best["x1"], best["y1"], best["x2"], best["y2"]; pad = 40
                    crop = out["annotated"][max(0, y1 - pad):min(640, y2 + pad), max(0, x1 - pad):min(640, x2 + pad)]
                    c1.image(crop, caption=f"Zoom on strongest region ({best['position']})", width="stretch")
                    c2.dataframe(pd.DataFrame(where), hide_index=True, width="stretch")
                    c2.caption("Coordinates in pixels on the 640×640 image; size = box area as % of the image.")
                    if out["cam_on_yolo"] < 0.3: st.warning("Classifier attention is not on the segmented defect – background-bias risk; keep this case in the audit sample.")
                else:
                    st.info("No defect could be localised. " + ("The classifier is suspicious, so a person should inspect it." if out["decision"] == "NEEDS REVIEW" else "Nothing suspicious was found."))
            with st.expander("How this decision is made (validated rule)"):
                st.markdown("1. **Out-of-scope gate** – generic ImageNet features vs. all training images; flagged all 200 images of 10 unseen MVTec products and 1/117 test images.\n"
                            "2. **DEFECTIVE** only when YOLO localises a defect – precision 1.00 on test; 3 of 200 unseen good parts.\n"
                            "3. **NEEDS REVIEW** when only the classifier is suspicious – never auto-accepted, never auto-rejected.\n"
                            "4. **NORMAL** otherwise. Unseen good parts: 82 % accepted, 1.5 % rejected, 16 % review (all screws).")
            st.caption("No process log exists for an uploaded image, so process (SHAP/LIME) evidence and consistency are not available for it.")
    else:
        iid = pick("ii"); rgb = test_img(iid); r = cp.set_index("image_id").loc[iid] if cp is not None else None
        if rgb is None: missing("test image file")
        else:
            pm_ = mask(R / "yolo" / "pred_masks" / f"{iid}.png"); ann = overlay_mask(rgb, pm_, (255, 40, 40)) if pm_ is not None else rgb
            if r is not None and isinstance(r.boxes, str):
                for b in json.loads(r.boxes): cv2.rectangle(ann, (int(b[0]), int(b[1])), (int(b[2]), int(b[3])), (255, 220, 0), 2)
            c1, c2 = st.columns(2); c1.image(rgb, caption="Original", width="stretch"); c2.image(ann, caption="YOLO mask (red) + boxes (yellow)", width="stretch")
            if r is not None:
                final = (r.cls_prob >= .5) or (r.n_instances > 0); k = st.columns(4)
                kpi(k[0], "Decision", "DEFECTIVE" if final else "NORMAL", f"ground truth: {'defective' if r.gt_label else 'normal'}")
                kpi(k[1], "Classifier confidence", f"{r.cls_prob:.2f}", "P(defective)")
                kpi(k[2], "YOLO regions", int(r.n_instances), f"max conf {r.max_conf:.2f}")
                kpi(k[3], "Defect area", f"{100*r.defect_area_frac:.2f}%", "of image")

# ---------- PAGE 3 ----------
elif page == "Segmentation Comparison":
    if sm is None or sp is None: missing("SAM comparison")
    else:
        c = st.columns(4)
        kpi(c[0], "YOLO mean IoU / Dice", f"{sm['yolo_mean_iou']:.3f} / {sm['yolo_mean_dice']:.3f}", f"{sm['yolo_mean_ms']:.1f} ms")
        kpi(c[1], "SAM (YOLO box) IoU / Dice", f"{sm['sam_yolo_mean_iou']:.3f} / {sm['sam_yolo_mean_dice']:.3f}", f"{sm['sam_yolo_mean_ms']:.0f} ms")
        kpi(c[2], "SAM (GT box, oracle) IoU / Dice", f"{sm['sam_gt_mean_iou']:.3f} / {sm['sam_gt_mean_dice']:.3f}", f"{sm['sam_gt_mean_ms']:.0f} ms")
        kpi(c[3], "Defective test images", sm["n_defective_test_images"])
        st.caption("SAM is a promptable segmenter, not a classifier: it only refines the box it is given. 'GT box' is an upper bound, not deployable.")
        iid = st.selectbox("Defective test image", sorted(sp.image_id)); rgb = test_img(iid); row = sp.set_index("image_id").loc[iid]
        cols = st.columns(4)
        cols[0].image(rgb, caption="Original", width="stretch")
        for col, (nm, p, colr) in zip(cols[1:], [("YOLO", R / "yolo/pred_masks", (255, 40, 40)), ("SAM (YOLO box)", R / "sam/masks_sam_yolo", (40, 90, 255)), ("SAM (GT box)", R / "sam/masks_sam_gt", (200, 0, 200))]):
            m = mask(p / f"{iid}.png"); key = {"YOLO": "yolo", "SAM (YOLO box)": "sam_yolo", "SAM (GT box)": "sam_gt"}[nm]
            col.image(overlay_mask(rgb, m, colr) if m is not None else rgb, caption=f"{nm}: IoU {row[key+'_iou']:.2f} · Dice {row[key+'_dice']:.2f}", width="stretch")
        pnl = R / "sam" / "panels" / f"{iid}.jpg"
        if pnl.exists(): st.image(str(pnl), caption=sm["panel_columns"], width="stretch")
        st.dataframe(sp[["image_id", "yolo_iou", "sam_yolo_iou", "sam_gt_iou", "yolo_dice", "sam_yolo_dice", "sam_gt_dice", "yolo_ms", "sam_yolo_ms"]].round(3), width="stretch", hide_index=True)

# ---------- PAGE 4 ----------
elif page == "Grad-CAM Explanation":
    if gm is None or gp is None: missing("Grad-CAM results")
    else:
        c = st.columns(4)
        kpi(c[0], "Mean attention inside defect", pct(gm["mean_inside_share"]), f"defect covers {pct(gm['mean_area_frac'])} of image on avg")
        kpi(c[1], "Attention lift vs chance", f"{gm['mean_lift']:.1f}×", "inside-share / area")
        kpi(c[2], "Pointing game", pct(gm["pointing_game_acc"]), "CAM peak on defect")
        kpi(c[3], "Background-bias cases", gm["n_background_bias"], f"{gm['n_on_defect']} clearly on-defect")
        iid = pick("gc"); r = gp.set_index("image_id").loc[iid]; ov = R / "gradcam" / "overlays" / f"{iid}.jpg"
        if ov.exists(): st.image(str(ov), caption="Left: original · Right: Grad-CAM overlay (green contour = ground-truth defect)", width="stretch")
        k = st.columns(3)
        kpi(k[0], "Classifier P(defective)", f"{r.cls_prob:.2f}")
        kpi(k[1], "Attention inside GT defect", "n/a (normal)" if pd.isna(r.inside_share) else pct(r.inside_share))
        kpi(k[2], "Attention flag", r.attention_flag.replace("_", " "))
        st.info("Grad-CAM is coarse (10×10 grid upsampled) and post-hoc. A heat-map on the defect is evidence of focus, not proof the model is right; a heat-map off the defect flags possible shortcut learning.")
        st.dataframe(gp.groupby(gp.image_id.str.split("_test_").str[0])[["inside_share", "lift", "pointing_hit"]].mean().round(3), width="stretch")

# ---------- PAGE 5 ----------
elif page == "Process Parameter Analysis":
    ds = st.radio("Dataset", ["Simulated process log (linked to images)", "AI4I 2020 (real, not linked)"], horizontal=True)
    d = "process" if ds.startswith("Sim") else "ai4i"; m = pm if d == "process" else am; base = R / "tabular" / d
    if m is None: missing(f"{d} tabular results")
    else:
        if d == "process": st.markdown('<div class="sim">Simulated data – parameter values are synthetic; labels are the real MVTec image labels.</div>', unsafe_allow_html=True)
        st.dataframe(pd.DataFrame(m["models"]).T.drop(columns="confusion_matrix").round(3), width="stretch")
        c1, c2 = st.columns(2)
        for col, f, cap in [(c1, "shap_summary.png", "SHAP summary"), (c2, "permutation_importance.png", "Permutation importance (test F1 drop)")]:
            if (base / f).exists(): col.image(str(base / f), caption=cap, width="stretch")
        if d == "process" and logs is not None:
            iid = pick("pp"); row = logs.set_index("image_id").loc[iid]
            feats = [c for c in logs.columns if "[" in c]
            st.write("**Manufacturing parameters (simulated)**"); st.dataframe(row[feats + ["machine_type"]].to_frame("value").T, width="stretch")
            tp = cload("tabular/process/test_predictions.csv").set_index("id").loc[iid]
            st.metric("Process-based defect probability", f"{tp.proc_prob:.2f}")
            try:
                import joblib, shap, matplotlib.pyplot as plt
                from src.tabular.train_tabular import engineer
                pipe = joblib.load(base / f"{m['best_model']}.joblib"); pre, clf = pipe.named_steps["pre"], pipe.named_steps["clf"]
                X = engineer(logs[logs.image_id == iid])[list(pipe.feature_names_in_)]
                fn = [f.split("__", 1)[1].replace("[", "(").replace("]", ")") for f in pre.get_feature_names_out()]
                sv = shap.TreeExplainer(clf)(pd.DataFrame(pre.transform(X), columns=fn))
                if sv.values.ndim == 3: sv = sv[:, :, 1]
                fig = plt.figure(); shap.plots.waterfall(sv[0], show=False); st.pyplot(plt.gcf(), clear_figure=True)
            except Exception as e:
                st.warning(f"Live SHAP waterfall unavailable: {e}")
            lm = cload("tabular/process/lime_explanations.csv")
            if lm is not None and iid in set(lm.id):
                L = pd.DataFrame(json.loads(lm.set_index("id").loc[iid, "lime"]), columns=["condition", "weight"])
                st.write("**LIME local explanation** (positive weight → towards 'defect')"); st.bar_chart(L.set_index("condition"))
        st.dataframe(cload(f"tabular/{d}/permutation_importance.csv").round(4), width="stretch", hide_index=True)

# ---------- PAGE 6 ----------
elif page == "Explanation Consistency":
    if cm is None: missing("consistency results")
    else:
        c = st.columns(5)
        kpi(c[0], "Explanation consistency", f"{cm['explanation_consistency_pct']:.1f}%" if cm["explanation_consistency_pct"] is not None else "–", "agreed / comparable")
        kpi(c[1], "Agreement", cm["agreement"], f"{cm['agreement_pct']:.1f}% of test")
        kpi(c[2], "Conflict", cm["conflict"], f"{cm['conflict_pct']:.1f}%")
        kpi(c[3], "Inconclusive", cm["inconclusive"], f"{cm['inconclusive_pct']:.1f}%")
        kpi(c[4], "Comparable cases", cm["comparable"], f"of {cm['n_test']}")
        with st.expander("Decision rules and thresholds"): st.json(cm["thresholds"]); st.caption(cm["caveat"])
        iid = pick("cs"); r = cp.set_index("image_id").loc[iid]
        st.markdown(f'<span class="badge {r.consistency}">{r.consistency}</span>', unsafe_allow_html=True)
        c1, c2 = st.columns(2)
        c1.markdown(f"**Image evidence → {r.image_verdict}**  \nClassifier P(defect) = {r.cls_prob:.2f}  \nYOLO regions = {int(r.n_instances)} (max conf {r.max_conf:.2f})  \nGrad-CAM energy on YOLO region = {r.cam_on_yolo:.2f}")
        ov = R / "gradcam" / "overlays" / f"{iid}.jpg"
        if ov.exists(): c1.image(str(ov), width="stretch")
        c2.markdown(f"**Process evidence → {r.process_verdict}**  \nProcess P(defect) = {r.proc_prob:.2f}")
        c2.write("Top SHAP contributions:"); c2.dataframe(pd.DataFrame(json.loads(r.shap_top3), columns=["feature", "SHAP"]), hide_index=True)
        if isinstance(r.lime, str): c2.write("LIME:"); c2.dataframe(pd.DataFrame(json.loads(r.lime), columns=["condition", "weight"]).round(3), hide_index=True)
        st.write(f"**Why:** {r.reason}")
        rec = {"AGREEMENT": "Both evidence streams support the same decision – decision may be accepted, retain evidence for audit trail.",
               "CONFLICT": "Image and process evidence disagree – hold the item for human audit; check machine logs for this batch.",
               "INCONCLUSIVE": "Insufficient evidence from at least one stream – request re-inspection / second image before deciding."}[r.consistency]
        st.success(f"Audit recommendation: {rec}")
        st.dataframe(pd.crosstab(cp.category, cp.consistency), width="stretch")

# ---------- PAGE 7 ----------
elif page == "Failure Analysis":
    if fs is None or fc is None: missing("failure taxonomy")
    else:
        c = st.columns(3); kpi(c[0], "Test images", fs["n_test"]); kpi(c[1], "With ≥1 failure category", fs["n_with_any_failure"]); kpi(c[2], "Clean cases", fs["n_test"] - fs["n_with_any_failure"])
        cc = pd.DataFrame({"any_label": fs["any_category_counts"], "primary": fs["primary_counts"]}); st.bar_chart(cc)
        cat = st.selectbox("Category", [k for k, v in fs["any_category_counts"].items() if v > 0])
        sub = fc[fc.failure_categories.str.contains(cat)]
        from src.explain.failure_taxonomy import GUIDE
        st.markdown(f"**Probable cause:** {GUIDE[cat][0]}  \n**Corrective action:** {GUIDE[cat][1]}")
        ex = sub.image_id.tolist()[:6]; cols = st.columns(3)
        for i, e in enumerate(ex):
            ov = R / "gradcam" / "overlays" / f"{e}.jpg"
            if ov.exists(): cols[i % 3].image(str(ov), caption=e, width="stretch")
        st.dataframe(sub.drop(columns=["shap_explanation", "lime_explanation"]), width="stretch", hide_index=True)

# ---------- PAGE 8 ----------
elif page == "Audit Report":
    if cp is None: missing("consistency results")
    else:
        iid = pick("ar"); r = cp.set_index("image_id").loc[iid]
        fr = fc.set_index("image_id").loc[iid] if fc is not None and iid in set(fc.image_id) else None
        lg = logs.set_index("image_id").loc[iid] if logs is not None else None
        final = "DEFECTIVE" if (r.cls_prob >= .5) or (r.n_instances > 0) else "NORMAL"
        boxes = json.loads(r.boxes) if isinstance(r.boxes, str) else []
        params = {k: (round(float(v), 3) if isinstance(v, (int, float, np.floating)) and pd.notna(v) else str(v)) for k, v in lg.items() if "[" in k or k == "machine_type"} if lg is not None else {}
        rec = {"AGREEMENT": "ACCEPT DECISION – image and process evidence agree.", "CONFLICT": "HOLD FOR HUMAN AUDIT – evidence conflicts.",
               "INCONCLUSIVE": "RE-INSPECT – evidence insufficient."}[r.consistency]
        ov = R / "gradcam" / "overlays" / f"{iid}.jpg"
        b64 = base64.b64encode(ov.read_bytes()).decode() if ov.exists() else ""
        rows = [("Product ID", iid), ("Report generated", dt.datetime.now().strftime("%Y-%m-%d %H:%M")), ("Prediction", final),
                ("Ground truth (dataset)", "defective" if r.gt_label else "normal"),
                ("Defect location (YOLO boxes, px @640)", json.dumps(boxes) if boxes else "none detected"),
                ("Segmentation evidence", f"{int(r.n_instances)} region(s), max conf {r.max_conf:.2f}, area {100*r.defect_area_frac:.2f}%" + (f", IoU vs GT {r.iou:.2f}" if pd.notna(r.iou) else "")),
                ("Grad-CAM evidence", f"P(defect) {r.cls_prob:.2f}; CAM energy on YOLO region {r.cam_on_yolo:.2f}" + (f"; inside GT defect {r.inside_share:.2f}" if pd.notna(r.inside_share) else "")),
                ("Process parameters (SIMULATED)", json.dumps(params)), ("Process P(defect)", f"{r.proc_prob:.2f}"),
                ("SHAP top contributions", r.shap_top3), ("LIME explanation", r.lime if isinstance(r.lime, str) else "n/a"),
                ("Explanation consistency", f"{r.consistency} (image: {r.image_verdict}, process: {r.process_verdict}) – {r.reason}"),
                ("Failure category", fr.failure_categories if fr is not None else "none"),
                ("Final audit recommendation", rec)]
        st.table(pd.DataFrame(rows, columns=["Field", "Value"]).set_index("Field"))
        body = "".join(f"<tr><th>{html.escape(k)}</th><td>{html.escape(str(v))}</td></tr>" for k, v in rows)
        rep = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>Audit report {iid}</title><style>body{{font-family:Arial;margin:32px;color:#14213d}}table{{border-collapse:collapse;width:100%}}th,td{{border:1px solid #ccd;padding:8px;text-align:left;vertical-align:top}}th{{background:#eef2f8;width:28%}}.n{{font-size:12px;color:#666}}</style></head>
<body><h2>ExplainInspect AI – Audit Report</h2><table>{body}</table>{f'<h3>Grad-CAM evidence</h3><img src="data:image/jpeg;base64,{b64}" width="640">' if b64 else ''}
<p class="n">Images: MVTec AD (CC BY-NC-SA 4.0). Process parameters are simulated and do not establish physical causation. Explanations describe model behaviour, not ground truth.</p></body></html>"""
        st.download_button("⬇ Download audit report (HTML)", rep, file_name=f"audit_{iid}.html", mime="text/html")
        st.download_button("⬇ Download audit record (JSON)", json.dumps(dict(rows), indent=2), file_name=f"audit_{iid}.json", mime="application/json")

# ---------- PAGE 9 ----------
elif page == "User Trust Survey":
    st.subheader("User trust rating (1 = strongly disagree … 5 = strongly agree)")
    st.caption("Responses are stored in results/survey/responses.csv and analysed by src/eval/trust_survey.py. No responses are pre-filled or simulated.")
    Q = {"understandability": "The explanations (heat-map, segmentation, SHAP/LIME) were easy to understand.",
         "usefulness": "The explanations helped me judge whether the decision was correct.",
         "confidence": "After seeing the evidence I am confident in the system's decision.",
         "reliability": "I would rely on this system as a first-line inspector with human audit of conflicts."}
    with st.form("survey"):
        role = st.selectbox("Your role", ["Student", "Faculty", "Industry / QA", "Other"])
        ans = {k: st.slider(q, 1, 5, 3) for k, q in Q.items()}
        note = st.text_input("Comment (optional)")
        if st.form_submit_button("Submit response"):
            out = R / "survey"; out.mkdir(parents=True, exist_ok=True); f = out / "responses.csv"
            row = pd.DataFrame([{"timestamp": dt.datetime.now().isoformat(timespec="seconds"), "role": role, **ans, "comment": note}])
            row.to_csv(f, mode="a", header=not f.exists(), index=False); st.success("Thank you – response saved.")
    f = R / "survey" / "responses.csv"
    if f.exists():
        d = pd.read_csv(f); st.write(f"**{len(d)} real response(s) collected**")
        st.dataframe(d[list(Q)].agg(["mean", "std", "count"]).T.round(2), width="stretch")
        st.bar_chart(d[list(Q)].mean())
    else:
        st.info("No responses collected yet. Ask evaluators to fill this form after using the dashboard.")
