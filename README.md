# Real-Time Computer Vision Systems

**10 working real-time computer vision systems** in Python/OpenCV, from classical geometry to deep learning — built for the Computer Vision course at Universidad de Murcia. **Grade: 9.8/10 (Matrícula de Honor).**

## Highlights

| System | What it does | Numbers |
|---|---|---|
| 🚗 **Traffic counter** (`code/traffic/`) | Bidirectional vehicle counting on a live traffic-cam stream: MOG2 background subtraction, morphological cleanup, custom centroid tracker, counting line with direction detection, per-minute CSV log + plots | 10–12 ms/frame (**80–100 fps**), ~400 vehicles counted |
| 🎯 **YOLO11 fine-tuning** (`code/DL/`) | Full pipeline: auto-labelling, training on a custom 2-class dataset, real-time evaluation | 83–87% confidence, 3 dataset-debugging iterations documented |
| 📷 **Camera calibration + metric measurement** (`code/calibrate/`) | Chessboard calibration, FOV computation, interactive real-world measuring tools (grid overlay and homography rectification with RANSAC) | reprojection error **RMS 0.39 px**; validated against physical ground truth |
| 🕵️ **Surveillance bot** (`code/bot/`) | Motion detection with pre-buffer clip recording, YOLO classification, face anonymization, Telegram notifications on a separate thread | 0.5 s pre-buffer, >30% confidence filter |
| 🧩 **Sudoku AR solver** (`code/sudoku/`) | Grid detection, template-based OCR, backtracking solver, solution projected back with inverse homography | grid tracking 3–6 ms/frame (**25–30 fps**) |
| ✋ **Touchless gesture controller** | MediaPipe Hands (21 landmarks) driving a 5-DOF controller with EMA smoothing | 12–20 ms/frame → 30 fps |
| 🔍 **Modular recognizer** (`code/recognition/`) | Plugin architecture with 3 hot-swappable methods: MediaPipe embeddings (cosine), Procrustes gesture matching, SIFT keypoints | SIFT ~10 ms/model |
| 📐 **Hough transform from scratch** | Vectorized NumPy implementation, quantitatively compared with OpenCV's C++ | 25–40 ms/frame, real time |
| 🌊 **Optical flow (Lucas-Kanade)** (`code/LK/`) | Pyramidal LK with back-tracking; classifies camera motion into 6 directions + angular velocity | 500 points in 4–8 ms/frame |
| 🪪 **Live ID-card photo swap** (`code/carnet/`) | SIFT + RANSAC homography + feathered blending, tracking the card in perspective | 15–25 fps |

![Traffic analysis](code/traffic/traffic_plot.png)

## Notes

- Datasets, test images and recorded clips are not included (size/privacy); each script documents its expected input. Pretrained weights (`yolo11n.pt`) download automatically via Ultralytics.
- The Telegram bot reads its token from an untracked `token.env`.
- Full 70-page report (methodology, math foundations, timing analysis and failure cases per system) available on request.

## Tech

Python · OpenCV · NumPy (vectorized) · Ultralytics YOLO11 · MediaPipe · Matplotlib · Telegram Bot API
