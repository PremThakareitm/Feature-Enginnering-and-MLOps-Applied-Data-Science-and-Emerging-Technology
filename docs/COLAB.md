# Running the GPU stages on Google Colab (as actually executed, 2026-12-09)

Runtime: Colab T4 GPU · Python 3.13 · torch 2.14.1+cu130 · Ultralytics 8.4.231 · numpy 2.4.6.
Local machine has no CUDA GPU, so stages 3–5 ran on Colab; everything else runs locally.

1. Upload `colab_upload/explaininspect_data.zip` (640-px JPG images, YOLO labels, GT masks, code, config)
   to the Colab Files panel. Cell 1 copies it to `MyDrive/ExplainInspect/` (persists across runtime resets),
   installs Ultralytics, disables its MLflow callback (crashed on first attempt), and runs
   `src/vision/yolo_train_eval.py` → `MyDrive/ExplainInspect/results/yolo` (80 epochs, 0.28 h).
2. Cell 2 runs `src/vision/gradcam_classifier.py` (ResNet-18, 15 epochs) and `src/vision/sam_compare.py`
   (SAM ViT-B, official checkpoint) → `results/gradcam`, `results/sam`.
3. Cell 3 zips `results/` (Grad-CAM maps as 8-bit PNG; SAM checkpoint excluded) → `explaininspect_results.zip`,
   which was extracted into this repo. A copy is kept in `colab_upload/`.

Issues met and fixed (kept for the record):
- MVTec's direct download URL returned 404 → data shipped as a zip instead.
- `ultralytics==8.3.40` failed with numpy 2.x (`np.trapz` removed) → upgraded to 8.4.x.
- Free-tier GPU quota exhausted on the first account → training re-run on a second account; same seed/config.
